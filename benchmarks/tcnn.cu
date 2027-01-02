// Fixed-layout host adapter for the upstream inference path. No padding or conversion.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#define TCNN_PRAGMA_UNROLL _Pragma("unroll")
#define CHECK_THROW(expr) if (!(expr)) throw std::invalid_argument(#expr)

namespace tcnn {
enum Layout { RM, CM };
template<typename T> struct GPUMatrixDynamic {
    T* ptr;
    uint32_t height, width;
    Layout order;
    T* data() const {return ptr;}
    uint32_t rows() const {return height;}
    uint32_t cols() const {return width;}
    uint32_t m() const {return height;}
    uint32_t stride() const {return order==CM ? height : width;}
    Layout layout() const {return order;}
};
template<typename T, Layout L=CM> using GPUMatrix=GPUMatrixDynamic<T>;
uint32_t div_round_up(uint32_t x,uint32_t y) {return (x+y-1)/y;}
namespace fmt {
inline const char* format(const char*,unsigned) {return "invalid batch";}
}
}
#include "vendor/tcnn_inference.cuh"

template<unsigned W>
void inference(__half* x,__half* weights,__half* y,unsigned n){
    using namespace tcnn;
    GPUMatrix<__half,RM> w{weights,W,16,RM};
    GPUMatrix<__half> input{x,16,n,CM},tmp{nullptr,W,n,CM},output{y,16,n,CM};
    mlp_fused_forward<W,__half,Activation::Tanh,true>(
        nullptr,Activation::None,w,input,tmp,&output,1);
}
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT int infer(__half* x,__half* weights,__half* y,unsigned width,unsigned n){
    if (!n || n%256 || (width!=64 && width!=128)) return -1;
    try {
        if(width==64) inference<64>(x,weights,y,n);
        else inference<128>(x,weights,y,n);
        return int(cudaGetLastError());
    } catch(const std::exception& e){
        fprintf(stderr,"%s\n",e.what());
        return -2;
    }
}
