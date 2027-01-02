#include "common.cuh"
#include "noMlp.h"
#include "../src/globals.h"

static noMlp m;
static void init() {
    modelconfig c;
    c.node_in=dims.front();
    c.node_out=dims.back();
    c.network=dims;
    c.batchsize=batch;
    c.lr=0.001f;
    c.activation=activationType::tanh;
    m.init(c);
    if (!m.adam_bias || !m.d_outputs) throw std::runtime_error("noMlp allocation failed");
    for (auto l:m.layers)
        params.push_back({static_cast<float *>(m.d_weights) + l.weight_index,
                          static_cast<float *>(m.d_bias) + l.bias_index,
                          static_cast<float *>(m.weights_grad) + l.weight_index,
                          static_cast<float *>(m.bias_grad) + l.bias_index});
    x = static_cast<float *>(m.d_inputs);
    target = static_cast<float *>(m.d_target);
    // memory.h and adam.h, including the transpose index and unused host-API buffers.
    allocated=4ull*(6ull*m.weightbuffersize+4ull*m.biasbuffersize+
        batch*(3ull*m.nodedatabuffersize+2ull*(c.node_in+c.node_out)));
}
static void release(){ m.close(); }
static void uploaded(){ convert_weights_to_column_major(m); }
static void zero(){ m.zero_grad(); }
static void forward(){
    prediction=m.forward_device(x,batch);
    if (!prediction) throw std::runtime_error("forward_device rejected input");
}
static void backward(){
    dx=m.backward_device(target,batch);
    if (!dx) throw std::runtime_error("backward_device rejected input");
}
static void update(){ m.step(); }

__global__ void empty_kernel() {}
API void empty_launches(int count) {
    for(int i=0;i<count;++i) empty_kernel<<<1,1>>>();
}


API int reset_batch(int n){
    try {
        if(n<1 || n>m.modeldata.batchsize) throw std::runtime_error("invalid batch");
        batch=n;
        m.zero_grad();
        m.adam_step=1;
        check(cudaMemset(m.adam_weights,0,sizeof(float2)*m.weightbuffersize));
        check(cudaMemset(m.adam_bias,0,sizeof(float2)*m.biasbuffersize));
    } GUARD;
}
