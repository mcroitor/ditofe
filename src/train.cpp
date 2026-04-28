#include "arguments.hpp"
#include "image.hpp"
#include "neural.hpp"
#include "utils.hpp"

#include <iostream>
#include <string>
#include <stdexcept>
#include <filesystem>
#include <random>
#include <numeric>
#include <algorithm>

using Ditofe::Arguments;
using Ditofe::Image;
using Ditofe::Neural::Cell;
using Ditofe::Neural::Layer;
using Ditofe::Neural::Network;

struct TrainOptions {
    std::string datasetRoot;
    int epochs;
    int batchSize;
    float learningRate;
    std::vector<int> hiddenLayers;
    std::string onlyOption;
    std::string modelPath;
};

void trainDataset(const std::string& type, const TrainOptions& options, std::mt19937& rng) {
    std::cout << "Training on " << type << " dataset..." << std::endl;
    const int classesCount = static_cast<int>(CLASS_LABELS.size());
    const auto samples = loadDatasetSamples(std::filesystem::path(options.datasetRoot) / type);
    DatasetSplit split = splitDatasetSamples(samples, rng);

    Network network;

    if(std::filesystem::exists(options.modelPath)) {
        std::cout << "Loading existing model: " << options.modelPath << std::endl;
        network = Network::Load(options.modelPath);
    }
    else {
        std::cout << "No existing model found, starting from scratch." << std::endl;
        int inputSize = split.trainInputs[0].size();
    
        // Build network architecture
        int previousSize = inputSize;
        for (const int hiddenSize : options.hiddenLayers) {
            network.AddLayer(Layer(previousSize, hiddenSize, Cell::ACTIVATION_RELU));
            previousSize = hiddenSize;
        }
        network.AddLayer(Layer(previousSize, classesCount, Cell::ACTIVATION_LINEAR));
    }

    std::string hiddenStr;
    const auto& netLayers = network.GetLayers();
    for (size_t i = 0; i + 1 < netLayers.size(); ++i) {
        if (i > 0) hiddenStr += ',';
        hiddenStr += std::to_string(netLayers[i].GetOutputSize());
    }

    std::cout << "Samples: train=" << split.trainInputs.size()
        << ", val=" << split.valInputs.size()
        << ", hidden=" << hiddenStr
        << std::endl;

    const int trainCount = static_cast<int>(split.trainInputs.size());
    std::vector<int> perm(trainCount);

    for (int epoch = 1; epoch <= options.epochs; ++epoch) {
        // Per-epoch shuffle of training indices
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);

        float epochLoss = 0.0f;
        float epochAcc = 0.0f;
        int   batches = 0;

        for (int offset = 0; offset < trainCount; offset += options.batchSize) {
            const int end = std::min(offset + options.batchSize, trainCount);
            std::vector<std::vector<float>> batchInputs;
            std::vector<int>                batchTargets;
            batchInputs.reserve(end - offset);
            batchTargets.reserve(end - offset);

            for (int i = offset; i < end; ++i) {
                batchInputs.push_back(split.trainInputs[perm[i]]);
                batchTargets.push_back(split.trainTargets[perm[i]]);
            }

            const auto metrics = network.TrainBatch(batchInputs, batchTargets, options.learningRate);
            epochLoss += metrics.loss;
            epochAcc += metrics.accuracy;
            ++batches;
        }

        const float trainLoss = epochLoss / std::max(1, batches);
        const float trainAcc = epochAcc / std::max(1, batches);
        const auto  val = network.Evaluate(split.valInputs, split.valTargets);

        std::printf("Epoch %02d/%02d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f\n",
            epoch, options.epochs, trainLoss, trainAcc, val.loss, val.accuracy);
    }

    network.Save(options.modelPath);
    std::cout << "Saved model: " << options.modelPath << std::endl;

}



int main(int argc, char** argv) {
    Arguments::Set({
        {"datasetRoot",    {"d",          "dataset",      "Path to dataset root",                          false, "./dataset"}},
        {"epochs",         {"e",          "epochs",       "Number of epochs",                              false, "50"}},
        {"batchSize",      {"b",          "batch-size",   "Batch size",                                    false, "32"}},
        {"learningRate",   {"l",          "lr",           "Learning rate",                                 false, "0.01"}},
        {"hidden",         {"h",          "hidden",       "Hidden layers, comma separated",                false, "128,64"}},
        {"only",           {"o",          "only",         "Train only light, dark or both",                false, "both"}},
        {"model",          {"m",          "model",        "Model name",                                    false, "network"}},
        {"help",           {"?",          "help",         "Show this help message",                        false, std::nullopt}},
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
        std::cout << "Usage: train [options]" << std::endl;
        std::cout << Arguments::Help() << std::endl;
        return 0;
    }

    const fs::path modelPath = "models/";

    if (!fs::exists(modelPath)) {
        fs::create_directory(modelPath);
    }

    const std::string datasetRoot = Arguments::GetValue("datasetRoot").value();
    const int epochs = std::stoi(Arguments::GetValue("epochs").value());
    const int batchSize = std::max(1, std::stoi(Arguments::GetValue("batchSize").value()));
    const float learningRate = std::stof(Arguments::GetValue("learningRate").value());
    const std::vector<int> hiddenLayers = parseCsvInt(Arguments::GetValue("hidden").value(), "hidden");
    const std::string onlyOption = Arguments::GetValue("only").value();
    if (onlyOption != "light" && onlyOption != "dark" && onlyOption != "both") {
        std::cerr << "Invalid value for --only: '" << onlyOption
                  << "'. Expected: light, dark, or both." << std::endl;
        return 1;
    }
    const std::string modelName = Arguments::GetValue("model").value();
    const fs::path lightModelFile = modelPath / (modelName + "_light.json");
    const fs::path darkModelFile = modelPath / (modelName + "_dark.json");

    std::cout << "Starting training with the following options:" << std::endl;
    std::cout << "  Dataset root: " << datasetRoot << std::endl;
    std::cout << "  Epochs: " << epochs << std::endl;
    std::cout << "  Batch size: " << batchSize << std::endl;
    std::cout << "  Learning rate: " << learningRate << std::endl;
    std::cout << "  Hidden layers: " << Arguments::GetValue("hidden").value() << std::endl;
    std::cout << "  Train only: " << onlyOption << std::endl;
    std::cout << "  Model name: " << modelName << std::endl;
    std::cout << "  Light model file: " << lightModelFile << std::endl;
    std::cout << "  Dark model file: " << darkModelFile << std::endl;

    TrainOptions options{
        datasetRoot,
        epochs,
        batchSize,
        learningRate,
        hiddenLayers,
        onlyOption,
        modelName
    };

    std::mt19937 rng(std::random_device{}());

    if (onlyOption == "light" || onlyOption == "both") {
        options.modelPath = lightModelFile.string();
        trainDataset("light", options, rng);
    }

    if (onlyOption == "dark" || onlyOption == "both") {
        options.modelPath = darkModelFile.string();
        trainDataset("dark", options, rng);
    }
    return 0;
}
