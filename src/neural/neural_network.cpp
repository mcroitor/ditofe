#include "neural_network.hpp"
#include "neural_json_utils.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace Ditofe::Neural {

    float Network::_softmaxElement(float logit, float maxLogit) {
        return std::exp(logit - maxLogit);
    }

    std::vector<float> Network::_softmax(const std::vector<float>& logits) {
        if (logits.empty()) {
            throw std::invalid_argument("Output vector must not be empty.");
        }

        float maxLogit = *std::max_element(logits.begin(), logits.end());
        std::vector<float> exp_vals;
        exp_vals.reserve(logits.size());
        float sum = 0.0f;

        for (float v : logits) {
            float e = _softmaxElement(v, maxLogit);
            exp_vals.push_back(e);
            sum += e;
        }

        if (sum <= 0.0f) {
            throw std::runtime_error("Softmax denominator is non-positive.");
        }

        std::vector<float> result;
        result.reserve(exp_vals.size());
        for (float e : exp_vals) {
            result.push_back(e / sum);
        }
        return result;
    }

    float Network::_crossEntropyLoss(const std::vector<float>& proba, int targetClass) {
        if (targetClass < 0 || targetClass >= (int)proba.size()) {
            throw std::invalid_argument("targetClass is out of range.");
        }

        float p = std::max(1e-12f, std::min(1.0f, proba[targetClass]));
        return -std::log(p);
    }

    int Network::_argMax(const std::vector<float>& values) {
        if (values.empty()) {
            throw std::invalid_argument("Values must not be empty.");
        }

        int bestIndex = 0;
        float bestValue = values[0];

        for (size_t i = 1; i < values.size(); i++) {
            if (values[i] > bestValue) {
                bestValue = values[i];
                bestIndex = (int)i;
            }
        }
        return bestIndex;
    }

    void Network::AddLayer(const Layer& layer) {
        if (!_layers.empty()) {
            int lastOutputSize = _layers.back().GetOutputSize();
            if (lastOutputSize != layer.GetInputSize()) {
                throw std::invalid_argument(
                    "Layer size mismatch: previous outputSize must match next inputSize.");
            }
        }
        _layers.push_back(layer);
    }

    std::vector<float> Network::Forward(const std::vector<float>& input) {
        if (_layers.empty()) {
            throw std::runtime_error("Network has no layers.");
        }

        std::vector<float> output = input;
        for (auto& layer : _layers) {
            output = layer.Forward(output);
        }
        return output;
    }

    std::vector<float> Network::PredictProba(const std::vector<float>& input) {
        auto logits = Forward(input);
        return _softmax(logits);
    }

    int Network::PredictClass(const std::vector<float>& input) {
        auto proba = PredictProba(input);
        return _argMax(proba);
    }

    Network::TrainSampleResult Network::_trainSampleInternal(const std::vector<float>& input,
                                                              int targetClass,
                                                              float learningRate,
                                                              bool applyGradients) {
        if (learningRate <= 0.0f) {
            throw std::invalid_argument("learningRate must be greater than zero.");
        }

        auto logits = Forward(input);
        auto proba  = _softmax(logits);

        if (targetClass < 0 || targetClass >= (int)proba.size()) {
            throw std::invalid_argument("targetClass is out of output range.");
        }

        int predictedClass = _argMax(proba);

        // Gradient for logits under softmax + cross-entropy
        std::vector<float> dLossDLogits = proba;
        dLossDLogits[targetClass] -= 1.0f;

        // Backward pass
        std::vector<float> gradient = dLossDLogits;
        for (int i = (int)_layers.size() - 1; i >= 0; i--) {
            gradient = _layers[i].Backward(gradient);
        }

        if (applyGradients) {
            for (auto& layer : _layers) {
                layer.ApplyGradients(learningRate);
            }
        }

        return {_crossEntropyLoss(proba, targetClass), predictedClass};
    }

    float Network::TrainSample(const std::vector<float>& input, int targetClass, float learningRate) {
        auto result = _trainSampleInternal(input, targetClass, learningRate);
        return result.loss;
    }

    Network::BatchMetrics Network::TrainBatch(const std::vector<std::vector<float>>& inputs,
                                               const std::vector<int>& targets,
                                               float learningRate) {
        if (inputs.size() != targets.size()) {
            throw std::invalid_argument("inputs and targets must have the same length.");
        }
        if (inputs.empty()) {
            throw std::invalid_argument("Batch must not be empty.");
        }

        float totalLoss = 0.0f;
        int correct = 0;
        const float batchSize = static_cast<float>(inputs.size());

        // Накапливаем градиенты по всему батчу без применения
        for (size_t i = 0; i < inputs.size(); i++) {
            auto result = _trainSampleInternal(inputs[i], targets[i], learningRate,
                                               /*applyGradients=*/false);
            if (result.predictedClass == targets[i]) {
                correct++;
            }
            totalLoss += result.loss;
        }

        // Применяем усреднённые градиенты один раз: w -= lr * mean(grad)
        for (auto& layer : _layers) {
            layer.ApplyGradients(learningRate / batchSize);
        }

        return {
            totalLoss / batchSize,
            static_cast<float>(correct) / batchSize,
            static_cast<int>(inputs.size())
        };
    }

    Network::BatchMetrics Network::Evaluate(const std::vector<std::vector<float>>& inputs,
                                             const std::vector<int>& targets) {
        if (inputs.size() != targets.size()) {
            throw std::invalid_argument("inputs and targets must have the same length.");
        }
        if (inputs.empty()) {
            throw std::invalid_argument("Evaluation set must not be empty.");
        }

        float totalLoss = 0.0f;
        int correct = 0;

        for (size_t i = 0; i < inputs.size(); i++) {
            auto proba = PredictProba(inputs[i]);
            totalLoss += _crossEntropyLoss(proba, targets[i]);

            int prediction = _argMax(proba);
            if (prediction == targets[i]) {
                correct++;
            }
        }

        return {
            totalLoss / inputs.size(),
            static_cast<float>(correct) / inputs.size(),
            static_cast<int>(inputs.size())
        };
    }

    int Network::GetInputSize() const {
        if (_layers.empty()) {
            throw std::runtime_error("Network has no layers.");
        }
        return _layers[0].GetInputSize();
    }

    int Network::GetOutputSize() const {
        if (_layers.empty()) {
            throw std::runtime_error("Network has no layers.");
        }
        return _layers.back().GetOutputSize();
    }

    std::string Network::ToJson() const {
        Json::Value root;
        root["version"] = 1;
        Json::Value layers(Json::arrayValue);
        for (const auto& layer : _layers) {
            layers.append(JsonUtils::layerToValue(layer));
        }
        root["layers"] = layers;
        Json::StreamWriterBuilder writer;
        writer["indentation"] = "";
        return Json::writeString(writer, root);
    }

    Network Network::FromJson(const std::string& jsonStr) {
        Json::Value root = JsonUtils::parseJsonString(jsonStr);

        if (!root.isMember("layers") || !root["layers"].isArray()) {
            throw std::runtime_error("Network JSON missing or invalid 'layers' field.");
        }

        const Json::Value& jlayers = root["layers"];
        Json::StreamWriterBuilder wbuilder;
        wbuilder["indentation"] = "";
        Network net;
        for (const auto& jlayer : jlayers) {
            net.AddLayer(Layer::FromJson(Json::writeString(wbuilder, jlayer)));
        }
        return net;
    }

    void Network::Save(const std::string& path) const {
        std::ofstream file(path);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open file for writing: " + path);
        }
        file << ToJson();
    }

    Network Network::Load(const std::string& path) {
        std::ifstream file(path);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open file for reading: " + path);
        }
        std::stringstream buffer;
        buffer << file.rdbuf();
        return FromJson(buffer.str());
    }

} // namespace Ditofe::Neural
