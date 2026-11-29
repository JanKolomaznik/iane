#include <iane/algorithms/compact.hpp>
#include <iane/algorithms/fill.hpp>
#include <iane/execution/run_on.hpp>

#include "../common/cli.hpp"
#include "../common/io.hpp"

#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace record_compaction_example {

// Select pixels at or above the requested grayscale threshold.
struct bright_pixel {
	int threshold;

	IANE_DECL_HYBRID bool operator()(std::uint8_t aPixel, const iane::math::vec2i&) const
	{
		return aPixel >= threshold;
	}
};

// Encode a position as a record that can share a buffer with the count.
struct pixel_index {
	std::size_t width;

	IANE_DECL_HYBRID std::size_t operator()(std::uint8_t, const iane::math::vec2i& aPosition) const
	{
		return static_cast<std::size_t>(aPosition[1]) * width + aPosition[0];
	}
};

} // namespace record_compaction_example

namespace {

using image_t = iane::host_image<std::uint8_t, 2>;
using result_t = iane::host_image<std::size_t, 1>;

int record_capacity(const image_t& aImage, const cli::po::variables_map& aArgs)
{
	const auto maximum = iane::math::detail::element_count<2>(aImage.dimensions());
	if (aArgs.count("capacity")) {
		const int requested = aArgs["capacity"].as<int>();
		if (requested < 0 || requested == std::numeric_limits<int>::max()) {
			throw std::invalid_argument("Capacity must be nonnegative and leave room for the count");
		}
		return static_cast<int>(std::min(maximum, static_cast<std::size_t>(requested)));
	}
	if (maximum >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
		throw std::invalid_argument("Specify a bounded capacity for this image");
	}
	return static_cast<int>(maximum);
}

result_t collect_bright_pixels(const image_t& aImage, int aThreshold, int aCapacity,
	const iane::run_options& aOptions)
{
	// Stage a single output view. Its first slot contains the count and the rest contain indices.
	result_t result(aCapacity + 1);
	const auto width = static_cast<std::size_t>(aImage.dimensions()[0]);
	iane::run_prepared_on(aOptions, std::tuple{aImage.const_view()}, result.view(),
		[=](auto aSource, auto aDestination, auto aExecution) {
			using policy_t = iane::view_policy<decltype(aSource)>;
			const auto policy = static_cast<policy_t>(aExecution);
			const auto output = iane::collection_output{
				aDestination.subview(1, aCapacity), aDestination.subview(0, 1)};
			auto exec = std::make_unique<iane::execution_context<policy_t>>(policy);
			auto collect = exec->prepare(iane::compact_transform_position(
				record_compaction_example::bright_pixel{aThreshold},
				record_compaction_example::pixel_index{width}), aSource, output);
			iane::fill(aDestination, std::size_t{0}, policy);
			return [aSource, output, exec = std::move(exec), collect = std::move(collect)]() mutable {
				return exec->run(collect, aSource, output);
			};
		});
	return result;
}

void write_coordinates(const std::string& aPath, const result_t& aResult, int aWidth)
{
	const auto result = aResult.const_view();
	const auto total = result[0];
	const auto written = std::min(total, static_cast<std::size_t>(result.dimensions() - 1));
	std::ofstream output(aPath);
	output << "x,y\n";
	for (std::size_t i = 0; i < written; ++i) {
		const auto index = result[static_cast<int>(i + 1)];
		output << index % aWidth << ',' << index / aWidth << '\n';
	}
	output.close();
	if (!output) {
		throw std::runtime_error("Could not write CSV output: " + aPath);
	}
	std::cout << "selected=" << total << " written=" << written << '\n';
}

} // namespace

int main(int aArgc, char** aArgv)
{
	cli::po::options_description options("Record compaction options");
	options.add_options()
		("threshold", cli::po::value<int>()->default_value(128), "Minimum grayscale value (0 to 255)")
		("capacity", cli::po::value<int>(), "Maximum records to write (default: one slot per pixel)");

	return cli::run(aArgc, aArgv, "record_compaction", options,
		[](const std::string& aInputPath, const std::string& aOutputPath,
			const iane::run_options& aExecution, const cli::po::variables_map& aArgs) {
			const auto threshold = aArgs["threshold"].as<int>();
			if (threshold < 0 || threshold > 255) {
				throw std::invalid_argument("Threshold must be in [0, 255]");
			}
			const auto input = io::read_gray8(aInputPath);
			const auto result = collect_bright_pixels(input, threshold, record_capacity(input, aArgs), aExecution);
			write_coordinates(aOutputPath, result, input.dimensions()[0]);
		}, "Output CSV path");
}
