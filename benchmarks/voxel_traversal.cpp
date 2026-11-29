#include <iane/execution/run_on.hpp>
#include <iane/image/image.hpp>
#include <iane/resource/host/resource_host.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace {

void run_benchmark()
{
	constexpr int passes = 500;
	constexpr std::size_t threads = 4;
	constexpr std::size_t grain = 1024;
	const iane::run_options sampling{.warmup = 1, .runs = 5};
	std::optional<iane::cpu_executor> executor;
	const auto setup = iane::detail::elapsed_ms([&] { executor.emplace(threads); });
	std::cout << "pool_setup_ms=" << setup << " passes_per_sample=" << passes
		<< " parallel_threads=" << threads << " grain_size=" << grain << '\n';

	for (int edge : {32, 62}) {
		using image_t = iane::host_image<std::uint32_t, 3>;
		image_t block(image_t::extents_t{edge, edge, edge});
		const auto count = static_cast<std::size_t>(edge) * edge * edge;
		const auto run = [&](const char* aLabel, iane::cpu_policy aPolicy) {
			std::fill_n(block.pointer(), count, 0u);
			std::cout << "edge=" << edge << " mode=" << aLabel << '\n';
			iane::detail::run_samples(sampling, [&] {
				for (int pass = 0; pass < passes; ++pass) {
					iane::for_each(block.view(), [](std::uint32_t& aVoxel) { ++aVoxel; }, aPolicy);
				}
			});
			const auto expected = static_cast<std::uint32_t>(passes * (sampling.warmup + sampling.runs));
			if (!std::all_of(block.pointer(), block.pointer() + count,
				[=](std::uint32_t aVoxel) { return aVoxel == expected; })) {
				throw std::runtime_error("Voxel count differs from the expected number of traversals");
			}
		};
		run("serial", {.grain_size = grain});
		run("per_call_threads", {.threads = threads, .grain_size = grain});
		run("reused_pool", {.threads = threads, .grain_size = grain, .executor = &*executor});
	}
}

} // namespace

int main(int aArgc, char** aArgv)
{
	if (aArgc != 1) {
		std::cout << "Usage: voxel_traversal_benchmark [--help]\n";
		return aArgc == 2 && std::string_view(aArgv[1]) == "--help" ? 0 : 1;
	}
	try {
		run_benchmark();
		return 0;
	} catch (const std::exception& aError) {
		std::cerr << aError.what() << '\n';
		return 1;
	}
}
