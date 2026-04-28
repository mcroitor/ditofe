#include "arguments.hpp"
#include "image.hpp"
#include "utils.hpp"

#include <iostream>
#include <string>
#include <stdexcept>

using Ditofe::Arguments;
using Ditofe::Image;

int main(int argc, char** argv)
{

	Arguments::Set({
		{"inputDir",      {"i", "input",     "Path to input directory",                    false, "./input"}},
		{"outputDir",     {"o", "output",    "Path to output dataset directory",           false, "./dataset"}},
		{"cellSize",      {"c", "cell-size", "Cell size in pixels (equivalent to image-size)", false, "64"}},
		{"clean",         {std::nullopt, "clean",     "Remove existing dataset before creating a new one (1|0)", false, "0"}},
		{"deskew",        {std::nullopt, "deskew",    "Apply AutoDeskew before splitting (1|0)", false, "0"}},
		{"trim",          {std::nullopt, "trim",      "Apply trim pipeline before splitting (1|0)", false, "1"}},
		{"blackWhite",    {std::nullopt, "bw","Convert image to black and white before splitting (1|0)", false, "1"}},
		{"blackLevel",    {std::nullopt, "black","Black level threshold for binarization (0.0-1.0)", false, "0.5"}},
		{"help",          {"?", "help",      "Show this help message",                     false, std::nullopt}},
		});

	try {
		Arguments::Parse(argc, argv);
	}
	catch (const std::exception& ex) {
		std::cerr << "Argument error: " << ex.what() << std::endl;
		std::cerr << Arguments::Help() << std::endl;
		return 1;
	}

	if (Arguments::GetValue("help").value_or("") == "1") {
		std::cout << "Usage: prepare_dataset [options]" << std::endl;
		std::cout << Arguments::Help();
		return 0;
	}

	const std::string inputDir = Arguments::GetValue("inputDir").value();
	const std::string outputDir = Arguments::GetValue("outputDir").value();
	const int cellSize = std::stoi(Arguments::GetValue("cellSize").value());
	const bool clean = parseBoolOption(Arguments::GetValue("clean").value_or("0"), "clean");
	const bool deskew = parseBoolOption(Arguments::GetValue("deskew").value_or("0"), "deskew");
	const bool trim = parseBoolOption(Arguments::GetValue("trim").value_or("0"), "trim");
	const bool blackWhite = parseBoolOption(Arguments::GetValue("blackWhite").value_or("1"), "blackWhite");
	const float blackLevel = std::min(
		std::max(0.0f, 
			std::stof(
				Arguments::GetValue("blackLevel").value_or("0.5")
			)
		), 1.0f);

	std::cout << "Starting dataset preparation with the following options:" << std::endl;
	std::cout << "  Input directory: " << inputDir << std::endl;
	std::cout << "  Output directory: " << outputDir << std::endl;
	std::cout << "  Cell size: " << cellSize << "x" << cellSize << std::endl;
	std::cout << "  Clean existing dataset: " << clean << std::endl;
	std::cout << "  Apply AutoDeskew: " << deskew << std::endl;
	std::cout << "  Apply trim pipeline: " << trim << std::endl;
	std::cout << "  Convert to black and white: " << blackWhite << std::endl;
	std::cout << "  Black level: " << blackLevel << std::endl;

	auto structure = createDatasetDirectory(outputDir, clean);

	// read input directory.
	// for each PNG image:
	//   - exists corresponding .fen/.epd/.txt annotation file 
	//   - convert to grayscale
	//   - optionally apply AutoDeskew
	//   - optionally apply trim pipeline
	//   - split into 64 cells
	//   - resize each cell to cellSize x cellSize
	//   - save each cell in corresponding class subfolder based on annotation

	std::vector<fs::path> imageFiles;
	for (const auto& entry : fs::directory_iterator(inputDir)) {
		if (entry.is_regular_file() && entry.path().extension() == ".png") {
			imageFiles.push_back(entry.path());
		}
	}

	BoardCellExtractionOptions extractionOptions{
		.outputCellSize = cellSize,
		.applyDeskew = deskew,
		.applyTrim = trim,
		.toBlackWhite = blackWhite,
		.blackLevel = blackLevel,
	};

	for (const auto& imagePath : imageFiles) {
		auto annotation = findBoardAnnotation(imagePath);
		if (!annotation.has_value()) {
			std::cerr << "Warning: No annotation found for image " << imagePath << ", skipping." << std::endl;
			continue;
		}

		auto cells = extractBoardCells(imagePath, extractionOptions);

		std::array<std::string, 64> labels = parseBoardPlacement(annotation->value);

		for (size_t i = 0; i < cells.size(); ++i) {
			const int row = static_cast<int>(i) / 8;
			const int col = static_cast<int>(i) % 8;
			if ((row + col) % 2 == 0) { // light square
				fs::path savePath = structure.lightClassDirs[labels[i]] / (imagePath.stem().string() + "_cell" + std::to_string(i) + ".png");
				cells[i].Save(savePath.string());
			}
			else { // dark square
				fs::path savePath = structure.darkClassDirs[labels[i]] / (imagePath.stem().string() + "_cell" + std::to_string(i) + ".png");
				cells[i].Save(savePath.string());
			}
		}
	}

	std::cout << "Dataset preparation completed successfully." << std::endl;

	return 0;
}