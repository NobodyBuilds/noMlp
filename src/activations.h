#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <type_traits>

template <typename fp>
inline __device__ fp activation(fp input, int type)
{
	using Compute = std::conditional_t<std::is_same_v<fp, double>, double, float>;
	const Compute x = static_cast<Compute>(input);

	switch (type)
	{
	case 1: // Tanh
		return static_cast<fp>(std::tanh(x));

	case 2: // ReLU
		return x > Compute{0} ? input : fp{0.0f};

	case 3: // Leaky ReLU
		return x > Compute{0} ? input : static_cast<fp>(Compute{0.01} * x);
	case 4: // SiLU
	{
		return static_cast<fp>(x / (Compute{1} + std::exp(-x)));
	}
	default:
		return input;
	}
}

template <typename fp>
inline __device__ fp dslope(fp input, int type)
{
	using Compute = std::conditional_t<std::is_same_v<fp, double>, double, float>;
	const Compute x = static_cast<Compute>(input);

	switch (type)
	{
	case 1: // Tanh
	{
		const Compute t = std::tanh(x);
		return static_cast<fp>(Compute{1} - t * t);
	}
	case 2: // ReLU
		return x > Compute{0} ? fp{1.0f} : fp{0.0f};
	case 3: // LeakyReLU
		return x > Compute{0} ? fp{1.0f} : static_cast<fp>(Compute{0.01});
	case 4: // SiLU derivative
	{
		const Compute s = Compute{1} / (Compute{1} + std::exp(-x));
		return static_cast<fp>(s + x * s * (Compute{1} - s));
	}

	default:
		return fp{1.0f};
	}
}
