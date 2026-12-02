#include <iane/algorithms/copy.hpp>
#include <iane/algorithms/patch_match.hpp>
#include <iane/execution/cpu_executor.hpp>
#include <iane/execution/run_on.hpp>
#include <iane/image/image.hpp>
#include <iane/resource/host/resource_host.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using coord_t = iane::math::vec2i;
using image_t = iane::host_image<float, 2>;
constexpr coord_t cExtent{1024, 768};
constexpr coord_t cShift{13, -7};
constexpr int cIterations = 5;

// Smooth value noise: random values averaged over 5 x 5 blocks, so patches resemble natural texture.
image_t smooth_noise(coord_t aExtent)
{
	image_t raw(aExtent);
	for (int y = 0; y < aExtent[1]; ++y) {
		for (int x = 0; x < aExtent[0]; ++x) {
			iane::math::random_stream random(5, static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y));
			raw.view()[coord_t{x, y}] = random.uniform();
		}
	}
	image_t image(aExtent);
	for (int y = 0; y < aExtent[1]; ++y) {
		for (int x = 0; x < aExtent[0]; ++x) {
			float sum = 0.0f;
			for (int dy = -2; dy <= 2; ++dy) {
				for (int dx = -2; dx <= 2; ++dx) {
					sum += raw.const_view()[coord_t{std::clamp(x + dx, 0, aExtent[0] - 1),
						std::clamp(y + dy, 0, aExtent[1] - 1)}];
				}
			}
			image.view()[coord_t{x, y}] = sum / 25.0f;
		}
	}
	return image;
}

image_t shifted(const image_t& aSource)
{
	image_t image(aSource.dimensions());
	const auto extent = aSource.dimensions();
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			image.view()[coord_t{x, y}] = aSource.const_view()[coord_t{std::clamp(x + cShift[0], 0, extent[0] - 1),
				std::clamp(y + cShift[1], 0, extent[1] - 1)}];
		}
	}
	return image;
}

struct configuration {
	iane::patch::schedule schedule;
	int radius;
};

const char* name(iane::patch::schedule aSchedule)
{
	switch (aSchedule) {
	case iane::patch::schedule::jump_flood:
		return "jump_flood";
	case iane::patch::schedule::checkerboard:
		return "checkerboard";
	default:
		return "scanline";
	}
}

// Fraction of interior queries whose best candidate is the exact shift.
template<int tK>
double exact_fraction(const iane::host_image<iane::patch::nearest<iane::patch::source_match, tK>, 2>& aField,
	int aRadius)
{
	std::size_t exact = 0;
	std::size_t total = 0;
	for (int y = aRadius + 8; y < cExtent[1] - aRadius - 8; ++y) {
		for (int x = aRadius + 16; x < cExtent[0] - aRadius - 16; ++x) {
			const auto& entry = aField.const_view()[coord_t{x, y}];
			exact += entry.candidate[0].position == coord_t{x + cShift[0], y + cShift[1]};
			++total;
		}
	}
	return static_cast<double>(exact) / static_cast<double>(total);
}

// Initialize and search once per sample; report throughput and the share of exact matches.
template<int tK>
void measure(const std::string& aLabel, const iane::run_options& aOptions, iane::cpu_policy aCpuPolicy,
	const configuration& aConfiguration, const image_t& aTarget, const image_t& aSource)
{
	using entry_t = iane::patch::nearest<iane::patch::source_match, tK>;
	iane::host_image<entry_t, 2> field(cExtent);
	std::cout << aLabel << " schedule=" << name(aConfiguration.schedule) << " radius=" << aConfiguration.radius
		<< " k=" << tK << '\n';
	iane::run_prepared_on(aOptions, std::tuple{aTarget.const_view(), aSource.const_view()}, field.view(),
		[&](auto aTargetView, auto aSourceView, auto aField, auto aExecution) {
			using policy_t = iane::view_policy<decltype(aField)>;
			auto policy = static_cast<policy_t>(aExecution);
			if constexpr (std::same_as<policy_t, iane::cpu_policy>) {
				policy = aCpuPolicy;
			}
			const iane::patch::translation_space<> space{cExtent, 1, aConfiguration.radius};
			const auto cost = iane::patch::make_ssd_cost(aTargetView,
				iane::patch::view_set<decltype(aSourceView)>(aSourceView), aConfiguration.radius);
			const iane::patch::all_queries queries{cExtent};
			auto context = std::make_shared<iane::execution_context<policy_t>>(policy);
			auto search = std::make_shared<decltype(context->prepare(iane::patch::patch_match(space, cost), queries,
				aField))>(context->prepare(iane::patch::patch_match(space, cost, iane::patch::search_options{
					.schedule = aConfiguration.schedule, .iterations = cIterations, .seed = 3, .rescore = false}),
				queries, aField));
			return [=] {
				iane::patch::initialize(space, cost, queries, aField, 3, policy);
				return context->run(*search, queries, aField);
			};
		});
	std::cout << "exact_fraction=" << exact_fraction(field, aConfiguration.radius) << '\n';
}

template<int tK>
void measure_all(const image_t& aTarget, const image_t& aSource, bool aCuda)
{
	const auto threads = std::max(1u, std::thread::hardware_concurrency());
	iane::cpu_executor executor(threads);
	const iane::run_options cpu_options{.backend = iane::backend::cpu, .warmup = 0, .runs = 1};
	const iane::run_options cuda_options{.backend = iane::backend::cuda, .warmup = 1, .runs = 3};
	for (const int radius : {2, 3}) {
		for (const auto schedule : {iane::patch::schedule::jump_flood, iane::patch::schedule::checkerboard,
			     iane::patch::schedule::scanline}) {
			const configuration setup{schedule, radius};
			measure<tK>("CPU " + std::to_string(threads) + " workers", cpu_options,
				iane::cpu_policy{threads, 4096, &executor}, setup, aTarget, aSource);
			if (aCuda && schedule != iane::patch::schedule::scanline) {
				measure<tK>("CUDA", cuda_options, {}, setup, aTarget, aSource);
			}
		}
	}
}

bool cuda_available()
{
#if defined(__CUDACC__)
	int devices = 0;
	const auto status = cudaGetDeviceCount(&devices);
	return status == cudaSuccess && devices > 0;
#else
	return false;
#endif
}

} // namespace

int main()
{
	const auto source = smooth_noise(cExtent);
	const auto target = shifted(source);
	const bool cuda = cuda_available();
	if (!cuda) {
		std::cout << "CUDA skipped: no usable device\n";
	}
	std::cout << "size=" << cExtent[0] << 'x' << cExtent[1] << " iterations=" << cIterations << '\n';
	measure_all<1>(target, source, cuda);
	measure_all<4>(target, source, cuda);
}
