#pragma once

#include "../precision.h"

template <typename fp>
__global__ void compute_delta(
    int n, int d, int l1_nout, int l1w, int l1_nin, int l1d, bool outlayer,
    const void *__restrict__ nodedata, void *dDelta, const void *__restrict__ dWeights,
    const void *__restrict__ dtarget, const void *__restrict__ dpreact, int nodedatasize,
    int activation_type, bool external_grad, bool softmax, int curbatch);

template <typename fp>
__global__ void accumulate_grad_bias(
    int n, int d, int lb, const void *dDelta, int nodedatasize, int curbatch, void *bias_grad);

template <typename fp>
__global__ void acumulate_grad_weights(
    int n, int nin, int l, int lw, int d, int l1d, const void *dDelta, const void *ddata,
    const void *dNodeData, int nodedatasize, int curbatch, void *weights_grad);

template <typename fp>
__global__ void input_grads(
    int nin, int nout, int nodedatasize, const void *__restrict__ d_delta,
    const void *__restrict__ d_weights, void *__restrict__ d_inputs_grad);

template <typename fp, typename fp2, typename fp4>
__global__ void proposed_tunebias(
    int n, int d, int lb, const void *dDelta, void *dBias, int nodedatasize, int curbatch,
    void *adam_bias, fp4 beta, ComputeType<fp> d_lr);

template <typename fp, typename fp2, typename fp4>
__global__ void proposed_tuneweights(
    int n, int nin, int l, int lw, int d, int l1d, const void *dDelta, const void *ddata,
    void *dWeights, const void *dNodeData, int nodedatasize, int curbatch, void *adam_weights,
    fp4 beta, ComputeType<fp> d_lr);

template <typename Index>
__global__ void convertr2c(
    void *indices, int n, int weight_index, int l_out, int lnin);

template <typename fp, typename Index>
__global__ void setcolumnweights(
    int n, const void *__restrict__ indices, void *buffer, const void *__restrict__ weights);

template <typename fp>
__global__ void solvelayersbatchinf(
    const int n, const int nin, const int w, const int d, const int b, const int p, bool isout,
    const void *__restrict__ dWeights, const void *__restrict__ dBias, void *dNodeData,
    const int nodedatasize, int activation_type, const void *__restrict__ input, bool isFirstLayer,
    int curbatch);

template <typename To, typename From>
__global__ void convert_device_buffer(
    std::size_t count, std::size_t cols, std::size_t stride, std::size_t offset, void *destination,
    const void *source);

template <typename d_f>
__global__ void d_softmax(
    int n, int didx, int nds, void *data);

template <typename fp, typename fp2, typename fp4>
__global__ void step_buffer(
    int n, int bias_n, void *weights, void *bias, const void *__restrict__ weights_grad,
    const void *__restrict__ bias_grad, void *adam_weights, void *adam_bias, fp4 beta,
    ComputeType<fp> d_lr, int samples);

template <typename fp>
__global__ void getloss(
    int curBatch, const void *dNodeData, const void *dTarget, int d, int outputCount,
    int nodedatasize, bool issoftmax, void *loss_buffer);

template <typename fp>
__global__ void solvelayersbatch(
    const int n, const int nin, const int w, const int d, const int b, const int p, bool isout,
    const void *__restrict__ dWeights, const void *__restrict__ dBias, void *preact,
    void *dNodeData, const int nodedatasize, int activation_type, const void *__restrict__ input,
    bool isFirstLayer, int curbatch);
