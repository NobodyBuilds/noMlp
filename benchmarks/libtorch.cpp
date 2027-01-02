// PyTorch C++/ATen frontend, one C ABI call per timed operation.
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/_fused_adam.h>
#include <ATen/ops/_foreach_add.h>
#include <vector>
#include <string>
#include <stdexcept>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

using at::Tensor;
namespace {
std::vector<Tensor> params, m, v, steps;
Tensor x, y, z;
std::string error;
const auto gpu = at::TensorOptions().device(at::kCUDA).dtype(at::kFloat);

void clear() {
    x.mutable_grad()=Tensor();
    for(auto& p:params) p.mutable_grad()=Tensor();
}
void forward() {
    z=x;
    for(size_t i=0; i<params.size(); i+=2) {
        if(i) z=z.tanh();
        z=at::linear(z,params[i],params[i+1]);
    }
}
void backward() {
    z.backward((z.detach()-y)/x.size(0));
}
void update() {
    at::NoGradGuard guard;
    std::vector<Tensor> grads;
    for(auto& p:params) grads.push_back(p.grad());
    at::_foreach_add_(steps,at::Scalar(1.0));
    at::_fused_adam_(params,grads,m,v,{},steps,0.001,0.9,0.999,0,1e-6,false,false);
}
void release() {
    x=Tensor(); y=Tensor(); z=Tensor();
    params.clear(); m.clear(); v.clear(); steps.clear();
}
}
#define END_CALL catch(const std::exception& e) {error=e.what(); return -1;} return 0
API const char* last_error(){return error.c_str();}
API size_t bytes_allocated(){return 0;} // Python samples the shared PyTorch allocator.
API int setup(int* dims,int n,int batch){
    try {
        release();
        x=at::empty({batch,dims[0]},gpu).set_requires_grad(true);
        y=at::empty({batch,dims[n-1]},gpu);
        for(int i=1;i<n;++i) {
            params.push_back(at::empty({dims[i],dims[i-1]},gpu).set_requires_grad(true));
            params.push_back(at::empty({dims[i]},gpu).set_requires_grad(true));
        }
        for(auto& p:params) {
            m.push_back(at::zeros_like(p));
            v.push_back(at::zeros_like(p));
            steps.push_back(at::zeros({},gpu));
        }
    } END_CALL;
}
API int transfer(int slot,int layer,float* host,int n,int upload){
    try {
        at::NoGradGuard guard;
        Tensor t;
        if(slot==0) t=x;
        else if(slot==1) t=y;
        else if(slot==2) t=z;
        else if(slot==3) t=x.grad();
        else {
            auto& p=params.at(2*layer+slot%2);
            t=slot>=6 ? p.grad() : p;
        }
        if(t.numel()!=n) throw std::invalid_argument("invalid transfer size");
        auto cpu=at::from_blob(host,t.sizes(),at::kFloat);
        if(upload) t.copy_(cpu);
        else cpu.copy_(t);
    } END_CALL;
}
API int run(int op){
    try {
        switch(op) {
            case 0: forward(); break;
            case 1: backward(); break;
            case 2: update(); break;
            case 3: clear(); forward(); backward(); update(); break;
            case 4: clear(); break;
            case 5:
                for(auto& t:m) t.zero_();
                for(auto& t:v) t.zero_();
                for(auto& t:steps) t.zero_();
                break;
            case 6: release(); break;
            case 7: { at::NoGradGuard guard; forward(); break; }
            default: throw std::invalid_argument("invalid operation");
        }
    } END_CALL;
}
