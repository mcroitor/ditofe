#include "neural_cell.hpp"
#include "neural_json_utils.hpp"
#include <algorithm>
#include <cmath>
#include <random>

namespace Ditofe::Neural {

    Cell::Cell(int inputSize, const std::string& activation)
        : _activation(activation) {
        if (inputSize <= 0) {
            throw std::invalid_argument("inputSize must be greater than zero.");
        }

        _weights.resize(inputSize);
        _gradWeights.resize(inputSize, 0.0f);

        // Xavier-like uniform initialization
        float limit = std::sqrt(6.0f / (inputSize + 1));
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dist(-limit, limit);

        for (int i = 0; i < inputSize; i++) {
            _weights[i] = dist(gen);
        }
        _bias = 0.0f;
    }

    std::vector<std::string> Cell::GetSupportedActivations() {
        return {ACTIVATION_LINEAR, ACTIVATION_RELU, ACTIVATION_SIGMOID, ACTIVATION_TANH};
    }

    float Cell::_activate(float z) const {
        if (_activation == ACTIVATION_LINEAR) {
            return z;
        } else if (_activation == ACTIVATION_RELU) {
            return std::max(0.0f, z);
        } else if (_activation == ACTIVATION_SIGMOID) {
            return 1.0f / (1.0f + std::exp(-z));
        } else if (_activation == ACTIVATION_TANH) {
            return std::tanh(z);
        }
        throw std::runtime_error("Unsupported activation: " + _activation);
    }

    float Cell::_activationDerivative(float z) const {
        if (_activation == ACTIVATION_LINEAR) {
            return 1.0f;
        } else if (_activation == ACTIVATION_RELU) {
            return z > 0.0f ? 1.0f : 0.0f;
        } else if (_activation == ACTIVATION_SIGMOID) {
            return _lastOutput * (1.0f - _lastOutput);
        } else if (_activation == ACTIVATION_TANH) {
            return 1.0f - (_lastOutput * _lastOutput);
        }
        throw std::runtime_error("Unsupported activation: " + _activation);
    }

    float Cell::Forward(const std::vector<float>& input) {
        if (input.size() != _weights.size()) {
            throw std::invalid_argument("Input size does not match neuron weights size.");
        }

        float z = _bias;
        for (size_t i = 0; i < input.size(); i++) {
            z += _weights[i] * input[i];
        }

        _lastInput  = input;
        _lastZ      = z;
        _lastOutput = _activate(z);
        return _lastOutput;
    }

    std::vector<float> Cell::Backward(float dLossDOutput) {
        if (_lastInput.empty()) {
            throw std::runtime_error("Backward() called before Forward().");
        }

        float dOutputDZ = _activationDerivative(_lastZ);
        float dLossDZ   = dLossDOutput * dOutputDZ;

        std::vector<float> dLossDInput(_weights.size());

        for (size_t i = 0; i < _weights.size(); i++) {
            _gradWeights[i] += dLossDZ * _lastInput[i];
            dLossDInput[i]   = dLossDZ * _weights[i];
        }
        _gradBias += dLossDZ;

        return dLossDInput;
    }

    void Cell::ApplyGradients(float learningRate) {
        if (learningRate <= 0.0f) {
            throw std::invalid_argument("learningRate must be greater than zero.");
        }

        for (size_t i = 0; i < _weights.size(); i++) {
            _weights[i] -= learningRate * _gradWeights[i];
        }
        _bias -= learningRate * _gradBias;

        ResetGradients();
    }

    void Cell::ResetGradients() {
        std::fill(_gradWeights.begin(), _gradWeights.end(), 0.0f);
        _gradBias = 0.0f;
    }

    void Cell::SetParameters(const std::vector<float>& weights, float bias) {
        if (weights.size() != _weights.size()) {
            throw std::invalid_argument("Weights size mismatch.");
        }
        _weights = weights;
        _bias    = bias;
        ResetGradients();
    }

    std::string Cell::ToJson() const {
        Json::StreamWriterBuilder writer;
        writer["indentation"] = "";
        return Json::writeString(writer, JsonUtils::cellToValue(*this));
    }

    Cell Cell::FromJson(const std::string& jsonStr) {
        Json::Value root = JsonUtils::parseJsonString(jsonStr);

        if (!root.isMember("weights") || !root.isMember("bias") || !root.isMember("activation")) {
            throw std::runtime_error("Cell JSON missing required fields.");
        }

        const Json::Value& jweights = root["weights"];
        if (!jweights.isArray() || jweights.empty()) {
            throw std::runtime_error("Cell JSON 'weights' must be a non-empty array.");
        }

        std::string activation = root["activation"].asString();
        float bias = root["bias"].asFloat();
        int n = static_cast<int>(jweights.size());

        Cell cell(n, activation);
        cell._bias = bias;
        for (int i = 0; i < n; i++) {
            cell._weights[i] = jweights[i].asFloat();
        }
        cell.ResetGradients();
        return cell;
    }

} // namespace Ditofe::Neural
