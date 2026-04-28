#include "arguments.hpp"
#include "image.hpp"
#include "neural.hpp"
#include "neural_utils.hpp"
#include "utils.hpp"

#include <iostream>

using Ditofe::Arguments;
using Ditofe::Image;
using Ditofe::Neural::Network;

struct EvalMetrics {
    float accuracy;
    std::vector<float> classAccuracies;
    std::vector<int> classCounts;
    std::vector<std::string> classLabels;
    struct Failure {
        fs::path path;
        std::string trueLabel;
        std::string predictedLabel;
    };
    std::vector<Failure> failures;
};

struct EvalOptions {
    std::string datasetRoot;
    std::string modelPath;
    float minAccuracy;
    float minClassAccuracy;
};

EvalMetrics evaluateNetwork(const EvalOptions& options) {
    Network network = Network::Load(options.modelPath);
    const auto samples = loadDatasetSamples(options.datasetRoot);

    EvalMetrics metrics;
    metrics.classLabels = CLASS_LABELS;
    metrics.classAccuracies.resize(CLASS_LABELS.size());

    int correct = 0;
    std::vector<int> classCorrect(CLASS_LABELS.size(), 0);
    std::vector<int> classTotal(CLASS_LABELS.size(), 0);

    for (const auto& sample : samples) {
        int predictedClass = network.PredictClass(sample.features);
        int trueClass = sample.label;

        if (predictedClass == trueClass) {
            correct++;
            classCorrect[trueClass]++;
        } else {
            metrics.failures.push_back({
                sample.path,
                CLASS_LABELS[static_cast<size_t>(trueClass)],
                CLASS_LABELS[static_cast<size_t>(predictedClass)]
            });
        }
        classTotal[trueClass]++;
    }

    metrics.accuracy = static_cast<float>(correct) / samples.size();
    metrics.classCounts = classTotal;
    for (size_t i = 0; i < CLASS_LABELS.size(); ++i) {
        metrics.classAccuracies[i] = classTotal[i] > 0 ? static_cast<float>(classCorrect[i]) / classTotal[i] : 0.0f;
    }
    return metrics;
}

void printEvalMetrics(const std::string& label, const EvalMetrics& metrics) {
    std::cout << label << " overall accuracy: " << metrics.accuracy << std::endl;
    for (size_t i = 0; i < metrics.classAccuracies.size(); ++i) {
        std::cout << "  Class " << metrics.classLabels[i] << ": " << metrics.classAccuracies[i]
                  << " (" << metrics.classCounts[i] << " samples)" << std::endl;
    }
    if (!metrics.failures.empty()) {
        std::cout << label << " failures (" << metrics.failures.size() << "):" << std::endl;
        for (const auto& f : metrics.failures) {
            std::cout << "  " << f.path.string()
                      << "  true=" << f.trueLabel
                      << "  predicted=" << f.predictedLabel << std::endl;
        }
    }
}

int main(int argc, char** argv) {
    Arguments::Set({
        {"datasetRoot",      {"d",          "dataset",            "Path to dataset root",                       false, "./dataset"}},
        {"model",            {"m",          "model",              "Model name",                                 false, "network"}},
        {"minAccuracy",      {"a",          "min-accuracy",       "Minimum required overall accuracy (0..1)",   false, "0.90"}},
        {"minClassAccuracy", {std::nullopt, "min-class-accuracy", "Minimum accuracy per class (0..1, 0=off)",   false, "0"}},
        {"help",             {"?",          "help",               "Show this help message",                     false, std::nullopt}},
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
        std::cout << "Usage: test [options]" << std::endl;
        std::cout << Arguments::Help() << std::endl;
        return 0;
    }

    const std::string datasetRoot = Arguments::GetValue("datasetRoot").value();
    const std::string modelName = Arguments::GetValue("model").value();
    const float minAccuracy = std::stof(Arguments::GetValue("minAccuracy").value());
    const float minClassAccuracy = std::stof(Arguments::GetValue("minClassAccuracy").value());

    if (minAccuracy < 0.0f || minAccuracy > 1.0f) {
        std::cerr << "Invalid value for --min-accuracy: must be in [0, 1]." << std::endl;
        return 1;
    }
    if (minClassAccuracy < 0.0f || minClassAccuracy > 1.0f) {
        std::cerr << "Invalid value for --min-class-accuracy: must be in [0, 1]." << std::endl;
        return 1;
    }

    const std::string lightModelFile = "models/" + modelName + "_light.json";
    const std::string darkModelFile = "models/" + modelName + "_dark.json";

    if (!fs::exists(lightModelFile) || !fs::exists(darkModelFile)) {
        std::cerr << "Model files not found: " << lightModelFile << " and/or " << darkModelFile << std::endl;
        return 1;
    }

    // eval light model
    EvalOptions lightOptions{
        datasetRoot + "/light",
        lightModelFile,
        minAccuracy,
        minClassAccuracy
    };
    EvalMetrics lightMetrics = evaluateNetwork(lightOptions);

    // eval dark model
    EvalOptions darkOptions{
        datasetRoot + "/dark",
        darkModelFile,
        minAccuracy,
        minClassAccuracy
    };
    EvalMetrics darkMetrics = evaluateNetwork(darkOptions);

    printEvalMetrics("Light model", lightMetrics);
    printEvalMetrics("Dark model", darkMetrics);

    if (lightMetrics.accuracy < minAccuracy) {
        std::cerr << "Light model accuracy " << lightMetrics.accuracy
            << " is below the required minimum of " << minAccuracy << std::endl;
        return 1;
    }
    if (darkMetrics.accuracy < minAccuracy) {
        std::cerr << "Dark model accuracy " << darkMetrics.accuracy
            << " is below the required minimum of " << minAccuracy << std::endl;
        return 1;
    }

    for (size_t i = 0; i < lightMetrics.classLabels.size(); ++i) {
        if (lightMetrics.classCounts[i] > 0 && lightMetrics.classAccuracies[i] < minClassAccuracy) {
            std::cerr << "Light model class " << lightMetrics.classLabels[i] << " accuracy "
                << lightMetrics.classAccuracies[i] << " is below the required minimum of "
                << minClassAccuracy << std::endl;
            return 1;
        }
        if (darkMetrics.classCounts[i] > 0 && darkMetrics.classAccuracies[i] < minClassAccuracy) {
            std::cerr << "Dark model class " << darkMetrics.classLabels[i] << " accuracy "
                << darkMetrics.classAccuracies[i] << " is below the required minimum of "
                << minClassAccuracy << std::endl;
            return 1;
        }
    }
    return 0;
}
