#include <iane/algorithms/copy.hpp>
#include <iane/algorithms/patch_match.hpp>
#include <iane/algorithms/transform.hpp>
#include <iane/execution/cpu_executor.hpp>
#include <iane/execution/run_on.hpp>

#include "../common/cli.hpp"
#include "../common/io.hpp"

#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace patch_reconstruct_example {

using pixel_t = iane::math::vec3f;
using rgb_image = iane::host_image<pixel_t, 2>;
using entry_t = iane::patch::nearest<iane::patch::source_match, 1>;

// Owning storage of the search on the backend of the staged views.
template<class TView>
struct backend_storage {
#if defined(__CUDACC__)
	template<class TValue>
	using image_t = std::conditional_t<iane::concepts::DeviceView<TView>,
		iane::device_image<TValue, 2>, iane::host_image<TValue, 2>>;
#else
	template<class TValue>
	using image_t = iane::host_image<TValue, 2>;
#endif

	image_t<entry_t> field;
	image_t<iane::patch::vote_sum<pixel_t>> votes;

	explicit backend_storage(iane::math::vec2i aExtent) : field(aExtent), votes(aExtent) {}
};

struct settings {
	int threads;
	int patch_radius;
	int iterations;
	iane::patch::schedule schedule;
	std::uint32_t seed;
};

iane::patch::schedule parse_schedule(const std::string& aName)
{
	if (aName == "automatic") {
		return iane::patch::schedule::automatic;
	}
	if (aName == "jump_flood") {
		return iane::patch::schedule::jump_flood;
	}
	if (aName == "checkerboard") {
		return iane::patch::schedule::checkerboard;
	}
	if (aName == "scanline") {
		return iane::patch::schedule::scanline;
	}
	throw std::invalid_argument("Schedule must be automatic, jump_flood, checkerboard or scanline");
}

// Root-mean-square difference over all channels, as a quality measure of the reconstruction.
double rmse(const rgb_image& aFirst, const rgb_image& aSecond)
{
	const auto extent = aFirst.dimensions();
	double sum = 0.0;
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			const auto first = aFirst.const_view()[iane::math::vec2i{x, y}];
			const auto second = aSecond.const_view()[iane::math::vec2i{x, y}];
			for (int c = 0; c < 3; ++c) {
				sum += (first[c] - second[c]) * static_cast<double>(first[c] - second[c]);
			}
		}
	}
	return std::sqrt(sum / (3.0 * extent[0] * extent[1]));
}

rgb_image to_float(const iane::host_image<io::rgb8_pixel, 2>& aImage)
{
	rgb_image result(aImage.dimensions());
	const auto extent = aImage.dimensions();
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			const auto pixel = aImage.const_view()[iane::math::vec2i{x, y}];
			result.view()[iane::math::vec2i{x, y}] = pixel_t{pixel.r / 255.0f, pixel.g / 255.0f, pixel.b / 255.0f};
		}
	}
	return result;
}

iane::host_image<io::rgb8_pixel, 2> to_rgb8(const rgb_image& aImage)
{
	const auto to_byte = [](float aValue) {
		return static_cast<std::uint8_t>(std::lround(std::clamp(aValue, 0.0f, 1.0f) * 255.0f));
	};
	iane::host_image<io::rgb8_pixel, 2> result(aImage.dimensions());
	const auto extent = aImage.dimensions();
	for (int y = 0; y < extent[1]; ++y) {
		for (int x = 0; x < extent[0]; ++x) {
			const auto pixel = aImage.const_view()[iane::math::vec2i{x, y}];
			result.view()[iane::math::vec2i{x, y}] = {to_byte(pixel[0]), to_byte(pixel[1]), to_byte(pixel[2])};
		}
	}
	return result;
}

// Backend storage, prepared search and reconstruction steps of one staged image pair.
template<class TTarget, class TSource, class TOutput>
struct search_run {
	using policy_t = iane::view_policy<TOutput>;
	using sources_t = iane::patch::view_set<TSource>;
	using space_t = iane::patch::translation_space<>;
	using cost_t = iane::patch::ssd_cost<TTarget, sources_t>;
	using storage_t = backend_storage<TOutput>;
	using field_t = decltype(std::declval<storage_t&>().field.view());
	using search_t = decltype(std::declval<iane::execution_context<policy_t>&>().prepare(
		iane::patch::patch_match(std::declval<space_t>(), std::declval<cost_t>()),
		std::declval<iane::patch::all_queries>(), std::declval<field_t>()));

	space_t space;
	cost_t cost;
	iane::patch::all_queries queries;
	settings parameters;
	std::unique_ptr<iane::cpu_executor> executor;
	storage_t storage;
	iane::execution_context<policy_t> context;
	search_t search;

	search_run(space_t aSpace, cost_t aCost, iane::patch::all_queries aQueries, settings aSettings,
		policy_t aPolicy)
		: space(aSpace), cost(aCost), queries(aQueries), parameters(aSettings),
		  executor(make_executor(aSettings)), storage(aQueries.extent), context(with_threads(aPolicy)), search(context.prepare(iane::patch::patch_match(space, cost, iane::patch::search_options{
			  .schedule = aSettings.schedule, .iterations = aSettings.iterations, .seed = aSettings.seed,
			  .rescore = false}), queries, storage.field.view()))
	{
	}

	auto reconstruct(TOutput aOutput, policy_t aPolicy)
	{
		aPolicy = with_threads(aPolicy);
		const auto field = storage.field.view();
		const auto votes = storage.votes.view();
		iane::patch::initialize(space, cost, queries, field, parameters.seed, aPolicy);
		context.run(search, queries, field);
		iane::patch::clear_votes(votes, aPolicy);
		iane::patch::gather_votes(field, cost.sources, votes,
			iane::patch::vote_options{.radius = parameters.patch_radius}, aPolicy);
		return iane::patch::resolve_votes(votes, aOutput, aPolicy);
	}

private:
	static std::unique_ptr<iane::cpu_executor> make_executor(const settings& aSettings)
	{
		if constexpr (std::same_as<policy_t, iane::cpu_policy>) {
			if (aSettings.threads > 1) {
				return std::make_unique<iane::cpu_executor>(static_cast<std::size_t>(aSettings.threads));
			}
		}
		return nullptr;
	}

	// Run CPU passes on the example's worker pool. CUDA keeps the staged stream.
	policy_t with_threads(policy_t aPolicy) const
	{
		if constexpr (std::same_as<policy_t, iane::cpu_policy>) {
			if (executor) {
				aPolicy.threads = static_cast<std::size_t>(parameters.threads);
				aPolicy.executor = executor.get();
			}
		}
		return aPolicy;
	}
};

// Find a source patch for every target patch, then average the matched patches into the output.
rgb_image reconstruct(const rgb_image& aTarget, const rgb_image& aSource, const settings& aSettings,
	const iane::run_options& aOptions)
{
	rgb_image output(aTarget.dimensions());
	iane::run_prepared_on(aOptions, std::tuple{aTarget.const_view(), aSource.const_view()}, output.view(),
		[=](auto aTargetView, auto aSourceView, auto aOutput, auto aExecution) {
			const auto policy = static_cast<iane::view_policy<decltype(aOutput)>>(aExecution);
			const auto extent = aTargetView.dimensions();
			const auto source_extent = aSourceView.dimensions();
			const iane::patch::translation_space<> space{iane::math::vec2i{source_extent[0], source_extent[1]}, 1,
				aSettings.patch_radius};
			const auto sources = iane::patch::view_set<decltype(aSourceView)>(aSourceView);
			const auto cost = iane::patch::make_ssd_cost(aTargetView, sources, aSettings.patch_radius);
			const iane::patch::all_queries queries{iane::math::vec2i{extent[0], extent[1]}};
			// The returned callable owns the storage and the prepared search used by every invocation.
			auto run = std::make_shared<search_run<decltype(aTargetView), decltype(aSourceView), decltype(aOutput)>>(
				space, cost, queries, aSettings, policy);
			return [run, aOutput, policy]() { return run->reconstruct(aOutput, policy); };
		});
	return output;
}

} // namespace patch_reconstruct_example

int main(int aArgc, char** aArgv)
{
	namespace example = patch_reconstruct_example;
	cli::po::options_description options("Patch reconstruction options");
	options.add_options()
		("source", cli::po::value<std::string>()->required(), "Image that provides the patches")
		("threads", cli::po::value<int>()->default_value(0), "CPU worker threads, 0 for all hardware threads")
		("patch-radius", cli::po::value<int>()->default_value(3), "Half size of the square patch")
		("iterations", cli::po::value<int>()->default_value(5), "PatchMatch iterations")
		("schedule", cli::po::value<std::string>()->default_value("automatic"),
			"automatic, jump_flood, checkerboard or scanline (CPU only)")
		("seed", cli::po::value<unsigned>()->default_value(1), "Random seed");

	return cli::run(aArgc, aArgv, "patch_reconstruct", options,
		[](const std::string& aInputPath, const std::string& aOutputPath,
			const iane::run_options& aExecution, const cli::po::variables_map& aArgs) {
			const int threads = aArgs["threads"].as<int>();
			if (threads < 0) {
				throw std::invalid_argument("Thread count must be nonnegative");
			}
			const example::settings settings{
				threads == 0 ? static_cast<int>(std::max(1u, std::thread::hardware_concurrency())) : threads,
				aArgs["patch-radius"].as<int>(), aArgs["iterations"].as<int>(),
				example::parse_schedule(aArgs["schedule"].as<std::string>()), aArgs["seed"].as<unsigned>()};
			if (settings.patch_radius < 0 || settings.iterations < 0) {
				throw std::invalid_argument("Patch radius and iteration count must be nonnegative");
			}
			const auto target = example::to_float(io::read_rgb8(aInputPath));
			const auto source = example::to_float(io::read_rgb8(aArgs["source"].as<std::string>()));
			const auto size = source.dimensions();
			if (size[0] <= 2 * settings.patch_radius || size[1] <= 2 * settings.patch_radius) {
				throw std::invalid_argument("The source must be larger than one patch");
			}
			const auto output = example::reconstruct(target, source, settings, aExecution);
			std::cout << "reconstruction_rmse=" << example::rmse(output, target) << '\n';
			io::write_rgb8(aOutputPath, example::to_rgb8(output));
		});
}
