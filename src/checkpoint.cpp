#include <algorithm>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <exception>
#include <sstream>
#include <string>
#include <vector>
#include "noMlp.h"
#include "adam.h"
#include "globals.h"

namespace
{
template <typename T>
bool write_binary(const std::filesystem::path &path, const std::vector<T> &values)
{
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file)
        return false;

    file.write(reinterpret_cast<const char *>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(T)));
    file.close();
    return static_cast<bool>(file);
}

template <typename T>
bool read_binary(const std::filesystem::path &path, std::size_t count,
                 std::vector<T> &values)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || static_cast<std::streamoff>(file.tellg()) !=
                     static_cast<std::streamoff>(count * sizeof(T)))
        return false;

    file.seekg(0);
    std::vector<T> loaded(count);
    file.read(reinterpret_cast<char *>(loaded.data()),
              static_cast<std::streamsize>(loaded.size() * sizeof(T)));
    if (!file)
        return false;

    values.swap(loaded);
    return true;
}

const char *precision_name(floatType precision)
{
    switch (precision)
    {
    case floatType::FP64: return "FP64";
    case floatType::FP32: return "FP32";
    case floatType::FP16: return "FP16";
    case floatType::BF16: return "BF16";
    }
    return "";
}

bool matches_precision(const std::filesystem::path &path, floatType precision)
{
    std::ifstream file(path);
    std::string line;
    constexpr std::string_view key = "Float Precision: ";
    while (std::getline(file, line))
    {
        if (line.rfind(key, 0) == 0)
            return std::string_view(line).substr(key.size()) == precision_name(precision);
    }
    // Older checkpoints used FP32 for weights and Adam state.
    return precision == floatType::FP32;
}

template <typename T>
bool read_device(const void *source, std::vector<T> &destination, const char *label)
{
    return geterror(label, cudaMemcpy(destination.data(), source, destination.size() * sizeof(T),
                                      cudaMemcpyDeviceToHost));
}

template <typename T>
bool write_device(void *destination, const std::vector<T> &source, const char *label)
{
    return geterror(label, cudaMemcpy(destination, source.data(), source.size() * sizeof(T),
                                      cudaMemcpyHostToDevice));
}

bool read_network(const std::filesystem::path &path, std::vector<int> &network)
{
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line))
    {
        constexpr char key[] = "Network Structure:";
        if (line.rfind(key, 0) != 0)
            continue;

        std::string value = line.substr(sizeof(key) - 1);
        for (char &ch : value)
            if (ch == '-' || ch == '>')
                ch = ' ';

        std::istringstream input(value);
        int nodes = 0;
        while (input >> nodes)
            network.push_back(nodes);
        return !network.empty();
    }
    return false;
}

bool read_adam_step(const std::filesystem::path &path, int &step)
{
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line))
    {
        constexpr char key[] = "Adam Step:";
        if (line.rfind(key, 0) == 0)
        {
            std::istringstream input(line.substr(sizeof(key) - 1));
            return (input >> step) && step > 0;
        }
    }
    return false;
}
} // namespace

bool noMlp::save_checkpoint()
{
    try {
    if (modeldata.checkpoint_adrs == nullptr || *modeldata.checkpoint_adrs == '\0' ||
        d_weights == nullptr || d_bias == nullptr || adam_weights == nullptr || adam_bias == nullptr)
    {
        printf("nomlp: set a checkpoint address and initialize the model before saving\n");
        return false;
    }

    const std::filesystem::path directory(modeldata.checkpoint_adrs);
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error)
    {
        printf("nomlp: could not create checkpoint directory: %s\n", error.message().c_str());
        return false;
    }

    std::vector<float> host_weights, host_biases;
    const bool saved = dispatch_precision(precision(), [&]<typename fp> {
        using fp2 = typename FPTypes<fp>::type2;
        std::vector<fp> weights(weightbuffersize), biases(biasbuffersize);
        std::vector<fp2> weight_moments(weightbuffersize), bias_moments(biasbuffersize);

        if (!read_device(d_weights, weights, "copy checkpoint weights") ||
            !read_device(d_bias, biases, "copy checkpoint biases") ||
            !read_device(adam_weights, weight_moments, "copy checkpoint Adam weights") ||
            !read_device(adam_bias, bias_moments, "copy checkpoint Adam biases") ||
            !write_binary(directory / "weights.bin", weights) ||
            !write_binary(directory / "bias.bin", biases) ||
            !write_binary(directory / "adam_weights.bin", weight_moments) ||
            !write_binary(directory / "adam_bias.bin", bias_moments))
            return false;

        const auto to_float = [](fp value) { return static_cast<float>(value); };
        host_weights.resize(weights.size());
        host_biases.resize(biases.size());
        std::transform(weights.begin(), weights.end(), host_weights.begin(), to_float);
        std::transform(biases.begin(), biases.end(), host_biases.begin(), to_float);
        return true;
    });
    if (!saved)
    {
        printf("nomlp: failed writing checkpoint data\n");
        return false;
    }

    std::ofstream config(directory / "model_config.txt", std::ios::trunc);
    config << "Input Nodes: " << modeldata.node_in << '\n'
           << "Output Nodes: " << modeldata.node_out << '\n'
           << "Learning Rate: " << modeldata.lr << '\n'
           << "Float Precision: " << precision_name(precision()) << '\n'

           << "Network Structure: ";
    for (std::size_t i = 0; i < modeldata.network.size(); ++i)
    {
        if (i != 0)
            config << " -> ";
        config << modeldata.network[i];
    }
    config << '\n'
           << "Batch Size: " << modeldata.batchsize << '\n';

    config.close();
    if (!config)
    {
        printf("nomlp: failed writing checkpoint config\n");
        return false;
    }

    std::ofstream adam_config(directory / "adam_config.txt", std::ios::trunc);
    adam_config << "Beta 1: " << beta1 << '\n'
                << "Beta 2: " << beta2 << '\n'
                << "Adam Step: " << adam_step << '\n';
    adam_config.close();
    if (!adam_config)
    {
        printf("nomlp: failed writing Adam config\n");
        return false;
    }

    host_weights_array.swap(host_weights);
    host_bias_array.swap(host_biases);
    std::printf("nomlp: checkpoint saved\n");
    } catch (const std::exception &error) {
        printf("nomlp: checkpoint save failed: %s\n", error.what());
        return false;
    }
    return true;
}

bool noMlp::load_checkpoint()
{
    try {
    if (modeldata.checkpoint_adrs == nullptr || *modeldata.checkpoint_adrs == '\0' ||
        layers.empty() || d_weights == nullptr || d_bias == nullptr ||
        adam_weights == nullptr || adam_bias == nullptr)
    {
        printf("nomlp: set a checkpoint address and initialize the model before loading\n");
        return false;
    }

    const std::filesystem::path directory(modeldata.checkpoint_adrs);
    std::vector<int> saved_network;
    if (!read_network(directory / "model_config.txt", saved_network) || saved_network != modeldata.network)
    {
        printf("nomlp: checkpoint network does not match the initialized model\n");
        return false;
    }


    if (!matches_precision(directory / "model_config.txt", precision()))
    {
        printf("nomlp: checkpoint precision does not match the initialized model\n");
        return false;
    }

    int saved_adam_step = 0;
    if (!read_adam_step(directory / "adam_config.txt", saved_adam_step))
    {
        printf("nomlp: checkpoint Adam configuration is missing or invalid\n");
        return false;
    }

    const bool loaded = dispatch_precision(precision(), [&]<typename fp> {
        using fp2 = typename FPTypes<fp>::type2;
        std::vector<fp> weights, biases;
        std::vector<fp2> weight_moments, bias_moments;
        if (!read_binary(directory / "weights.bin", weightbuffersize, weights) ||
            !read_binary(directory / "bias.bin", biasbuffersize, biases) ||
            !read_binary(directory / "adam_weights.bin", weightbuffersize, weight_moments) ||
            !read_binary(directory / "adam_bias.bin", biasbuffersize, bias_moments))
            return false;

        return write_device(d_weights, weights, "load checkpoint weights") &&
               write_device(d_bias, biases, "load checkpoint biases") &&
               write_device(adam_weights, weight_moments, "load checkpoint Adam weights") &&
               write_device(adam_bias, bias_moments, "load checkpoint Adam biases") &&
               convert_weights_to_column_major(*this);
    });
    if (!loaded)
    {
        printf("nomlp: checkpoint data is missing or invalid\n");
        return false;
    }

    adam_step = saved_adam_step;
    std::vector<float>().swap(host_weights_array);
    std::vector<float>().swap(host_bias_array);
    std::printf("nomlp: checkpoint loaded\n");
    } catch (const std::exception &error) {
        printf("nomlp: checkpoint load failed: %s\n", error.what());
        return false;
    }
    return true;
}
