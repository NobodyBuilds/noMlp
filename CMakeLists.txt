cmake_minimum_required(VERSION 3.24)
project(noMlp LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_library(noMlp STATIC
    src/backpropbatched.cu
    src/backpropogation.cu
    src/checkpoint.cpp
    src/extras.cu
    src/inference_batched.cu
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
