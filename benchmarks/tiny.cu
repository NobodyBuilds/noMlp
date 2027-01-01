#include "common.cuh"
#include <cublas_v2.h>
#include "neural_layer_gpu.hpp"

using Buffer=std::unique_ptr<float,gpu::CudaDeleter>;
static Buffer buffer(size_t n){
    float* p=nullptr;
    check(cudaMalloc(&p,n*sizeof(float)));
    allocated+=n*sizeof(float);
    return Buffer(p);
}
struct Layer {
    Buffer w,b,dw,db;
    ActivationType act;
};
static std::vector<Layer> layers;
static std::vector<Buffer> a,delta;
static Buffer labels;
static cublasHandle_t handle;
static void init(){
    if(cublasCreate(&handle)!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS initialization failed");
    for(int n:dims){
        a.push_back(buffer(batch*n));
        delta.push_back(buffer(batch*n));
    }
    labels=buffer(batch*dims.back());
    x=a.front().get();
    prediction=a.back().get();
    dx=delta.front().get();
    target=labels.get();
    for(size_t i=0;i+1<dims.size();++i){
        int n=dims[i+1], k=n*dims[i];
        layers.push_back({buffer(k),buffer(n),buffer(k),buffer(n),
            i+2==dims.size()?ActivationType::NONE:ActivationType::TANH});
        auto& l=layers.back();
        params.push_back({l.w.get(),l.b.get(),l.dw.get(),l.db.get()});
    }
}
static void release(){
    layers.clear(); a.clear(); delta.clear(); labels.reset();
    if(handle) cublasDestroy(handle);
    handle=nullptr;
}
static void uploaded(){}
static void zero(){} // layer::backward overwrites all gradients
static void forward(){
    for(int i=0;i<layers.size();++i){
        auto& l=layers[i];
        gpu::layer::forward(handle,nullptr,l.w,l.b,a[i],a[i+1],
                            dims[i],dims[i+1],batch,l.act);
    }
}
static void backward(){
    // This upstream helper computes exactly Y - target.
    gpu::compute_delta_initial(delta.back(),a.back(),labels,batch,dims.back());
    for(int i=int(layers.size())-1;i>=0;--i){
        auto& l=layers[i];
        gpu::layer::activation_backward(nullptr,delta[i+1],a[i+1],batch,dims[i+1],l.act);
        gpu::layer::backward(handle,nullptr,l.w,a[i],delta[i+1],delta[i],
                             l.dw,l.db,dims[i],dims[i+1],batch);
    }
}
static void update(){
    for(int i=0;i<layers.size();++i){
        auto& l=layers[i];
        gpu::layer::sgd_update(nullptr,l.w,l.dw,0.001f,dims[i]*dims[i+1]);
        gpu::layer::sgd_update(nullptr,l.b,l.db,0.001f,dims[i+1]);
    }
}
