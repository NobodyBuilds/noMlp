cmake_minimum_required(VERSION 3.24)
project(noMlp LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_library(noMlp STATIC
    src/backpropbatched.cu
    src/backpropogation.cu
    src/checkpoint.cpp
    src/extras.cu
    src/inference_batched.cu
    src/kernel/accumulate_grad_bias.cu
    src/kernel/accumulate_grad_weights.cu
    src/kernel/compute_delta.cu
    src/kernel/convert_device_buffer.cu
    src/kernel/convertr2c.cu
    src/kernel/d_softmax.cu
    src/kernel/getloss.cu
    src/kernel/input_grad.cu
    src/kernel/proposed_tunebias.cu
    src/kernel/proposed_tuneweights.cu
    src/kernel/setcolumnweights.cu
    src/kernel/solvelayersbatch.cu
    src/kernel/solvelayersbatchinf.cu
    src/kernel/step_buffer.cu
    src/net.cu
    src/noMlp.cu
    src/softmax.cu
    src/step.cu
    src/train_batch.cu
)
target_include_directories(noMlp PUBLIC include)
target_link_libraries(noMlp PUBLIC CUDA::cudart)
target_compile_features(noMlp PUBLIC cxx_std_20 PRIVATE cuda_std_20)
set_target_properties(noMlp PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    ARCHIVE_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>"
)

install(TARGETS noMlp ARCHIVE DESTINATION lib)
install(FILES include/noMlp.h DESTINATION include)
