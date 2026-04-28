#include "arguments.hpp"
#include "image.hpp"
#include "neural.hpp"
#include "neural_utils.hpp"
#include "utils.hpp"

#include <iostream>

using Ditofe::Arguments;
using Ditofe::Image;
using Ditofe::Neural::Network;

int main(int argc, char** argv) {
    Arguments::Set({
        {"image",         {"i", "image",             "Path to chess board image",                           false, "./board.png"}},
        {"model",         {"m", "model",             "Model name",                                          false, "network"}},
        {"cellSize",      {"c", "cell-size",         "Cell size in pixels (equivalent to image-size)",      false, "64"}},
		{"deskew",        {std::nullopt, "deskew",   "Apply AutoDeskew before splitting (1|0)",             false, "0"}},
        {"trim",          {std::nullopt, "trim",     "Apply trim pipeline before splitting (1|0)",          false, "1"}},
        {"blackWhite",    {std::nullopt, "bw",       "Convert image to black and white before splitting (1|0)", false, "1"}},
        {"blackLevel",    {std::nullopt, "black",   "Black level threshold for binarization (0.0-1.0)",   false, "0.5"}},
        {"help",          {"?", "help",              "Show this help message",                              false, std::nullopt}},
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
        std::cout << "Usage: " << argv[0] << " [options]" << std::endl;
        std::cout << Arguments::Help();
        return 0;
    }

    const std::string imagePath = Arguments::GetValue("image").value();
    const std::string lightModelPath = "models/" + Arguments::GetValue("model").value() + "_light.json";
    const std::string darkModelPath = "models/" + Arguments::GetValue("model").value() + "_dark.json";
    const int cellSize = std::stoi(Arguments::GetValue("cellSize").value());
    const bool deskew = parseBoolOption(Arguments::GetValue("deskew").value_or("0"), "deskew");
    const bool trim = parseBoolOption(Arguments::GetValue("trim").value_or("0"), "trim");
    const bool blackWhite = parseBoolOption(Arguments::GetValue("blackWhite").value_or("1"), "blackWhite");
    const float blackLevel = std::min(
        std::max(0.0f, std::stof(Arguments::GetValue("blackLevel").value_or("0.5"))), 1.0f);

    if (!fs::exists(imagePath)) {
        std::cerr << "Input image not found: " << imagePath << std::endl;
        return 1;
    }

    if (!fs::exists(lightModelPath) || !fs::exists(darkModelPath)) {
        std::cerr << "Model files not found: " << lightModelPath << " and/or " << darkModelPath << std::endl;
        return 1;
    }

    Network lightNet = Network::Load(lightModelPath);
    Network darkNet = Network::Load(darkModelPath);

    BoardCellExtractionOptions extractionOptions{
        .outputCellSize = cellSize,
        .applyDeskew = deskew,
        .applyTrim = trim,
        .toBlackWhite = blackWhite,
        .blackLevel = blackLevel
    };
    auto cells = extractBoardCells(imagePath, extractionOptions);

    // prepare FEN string builder
    std::array<std::array<std::string, 8>, 8> boardLabels;
    for (size_t i = 0; i < cells.size(); ++i) {
        const auto data = cells[i].ToNormalizedArray();
        const int row = i / 8;
        const int col = i % 8;
        std::string predictedLabel;
        if((row + col) % 2 == 0) {
            predictedLabel = CLASS_LABELS[lightNet.PredictClass(data)];
        } else {
            predictedLabel = CLASS_LABELS[darkNet.PredictClass(data)];
        }
        boardLabels[row][col] = predictedLabel;
    }

    const std::string fenPlacement = boardLabelsToFen(boardLabels);
    std::cout << fenPlacement << std::endl;

    return 0;
}
