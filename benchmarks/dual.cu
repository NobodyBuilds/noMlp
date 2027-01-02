#include "common.cuh"
#include "matrix.cuh"
#include "KERNELS.cuh"
#include "gpu.inc"

static Matrix input;
static void reserve(Matrix& m, int rows, int cols){
    m.reserve(rows,cols);
    allocated+=4ull*rows*cols;
}
static void init(){
    reserve(input,batch,dims.front());
    x=input.data();
    nnData::layersGPU.resize(dims.size()-1);
    for(size_t i=0;i+1<dims.size();++i){
        auto& l=nnData::layersGPU[i];
        l.in=dims[i];
        l.neurons=dims[i+1];
        l.activationFunction=i+2==dims.size()?"linear":"tanh";
        reserve(l.weights,l.neurons,l.in);
        reserve(l.weights_transposed,l.in,l.neurons);
        reserve(l.biases,1,l.neurons);
        reserve(l.preActivations,batch,l.neurons);
        reserve(l.activations,batch,l.neurons);
        params.push_back({l.weights.data(),l.biases.data(),nullptr,nullptr});
    }
}
static void forward(){
    feedForwardGPU(input,batch);
    prediction=nnData::layersGPU.back().activations.data();
}
static void release(){ nnData::layersGPU.clear(); input=Matrix{}; }
static void uploaded(){}
static void zero(){}
static void backward(){ throw std::runtime_error("no input-gradient API"); }
static void update(){ throw std::runtime_error("inference only"); }
