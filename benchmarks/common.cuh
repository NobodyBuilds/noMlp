#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <memory>
#include <stdexcept>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

inline void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// Each DLL owns one model at a time. All buffers stay on the default stream.
static std::vector<int> dims;
static int batch;
static size_t allocated;
static float *x, *target, *prediction, *dx;
struct Params { float *w, *b, *dw, *db; };
static std::vector<Params> params;
static void init();
static void release();
static void forward();
static void backward();
static void update();
static void zero();
static void uploaded();
static std::string error;
API const char* last_error() { return error.c_str(); }
API size_t bytes_allocated() { return allocated; }

#define GUARD catch (const std::exception& e) {error=e.what(); return -1;} return 0
API int setup(int* shape, int n, int count) {
    try {
        dims.assign(shape,shape+n);
        batch=count;
        params.clear();
        allocated=0;
        init();
        check(cudaGetLastError());
    } GUARD;
}
API int transfer(int slot, int layer, float* host, int n, int upload) {
    try {
        auto p=params.at(layer);
        float* buffers[]={x,target,prediction,dx,p.w,p.b,p.dw,p.db};
        auto ptr=buffers[slot];
        if (upload) check(cudaMemcpy(ptr,host,n*sizeof(float),cudaMemcpyHostToDevice));
        else check(cudaMemcpy(host,ptr,n*sizeof(float),cudaMemcpyDeviceToHost));
    } GUARD;
}
API int run(int op) {
    try {
        switch(op) {
            case 0: forward(); break;
            case 1: backward(); break;
            case 2: update(); break;
            case 3: zero(); forward(); backward(); update(); break;
            case 4: zero(); break;
            case 5: uploaded(); break;
            case 6: release(); break;
            default: throw std::runtime_error("invalid operation");
        }
        check(cudaGetLastError());
    } GUARD;
}
