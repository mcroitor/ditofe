#include "neural_layer.hpp"
#include "neural_json_utils.hpp"

namespace Ditofe::Neural {

    Layer::Layer(int inputSize, int outputSize, const std::string& activation)
        : _inputSize(inputSize), _outputSize(outputSize) {
        if (inputSize <= 0 || outputSize <= 0) {
            throw std::invalid_argument("inputSize and outputSize must be greater than zero.");
        }

        for (int i = 0; i < outputSize; i++) {
            _cells.emplace_back(inputSize, activation);
        }
    }

    std::vector<float> Layer::Forward(const std::vector<float>& input) {
        if ((int)input.size() != _inputSize) {
            throw std::invalid_argument("Input size mismatch.");
        }

        std::vector<float> output;
        output.reserve(_outputSize);
        for (auto& cell : _cells) {
            output.push_back(cell.Forward(input));
        }
        return output;
    }

    std::vector<float> Layer::Backward(const std::vector<float>& dLossDOutput) {
        if ((int)dLossDOutput.size() != _outputSize) {
            throw std::invalid_argument("Gradient size mismatch.");
        }

        std::vector<float> dLossDInput(_inputSize, 0.0f);

        for (int i = 0; i < _outputSize; i++) {
            auto grad = _cells[i].Backward(dLossDOutput[i]);
            for (int j = 0; j < _inputSize; j++) {
                dLossDInput[j] += grad[j];
            }
        }

        return dLossDInput;
    }

    void Layer::ApplyGradients(float learningRate) {
        for (auto& cell : _cells) {
            cell.ApplyGradients(learningRate);
        }
    }

    void Layer::ResetGradients() {
        for (auto& cell : _cells) {
            cell.ResetGradients();
        }
    }

    std::string Layer::ToJson() const {
        Json::StreamWriterBuilder writer;
        writer["indentation"] = "";
        return Json::writeString(writer, JsonUtils::layerToValue(*this));
    }

    Layer Layer::FromJson(const std::string& jsonStr) {
        Json::Value root = JsonUtils::parseJsonString(jsonStr);

        if (!root.isMember("inputSize") || !root.isMember("outputSize") ||
            !root.isMember("activation") || !root.isMember("cells")) {
            throw std::runtime_error("Layer JSON missing required fields.");
        }

        int inputSize  = root["inputSize"].asInt();
        int outputSize = root["outputSize"].asInt();
        std::string activation = root["activation"].asString();
        const Json::Value& jcells = root["cells"];

        if (!jcells.isArray() || static_cast<int>(jcells.size()) != outputSize) {
            throw std::runtime_error("Layer JSON 'cells' count does not match outputSize.");
        }

        Layer layer(inputSize, outputSize, activation);
        Json::StreamWriterBuilder wbuilder;
        wbuilder["indentation"] = "";
        for (int i = 0; i < outputSize; i++) {
            layer._cells[i] = Cell::FromJson(Json::writeString(wbuilder, jcells[i]));
        }
        return layer;
    }

} // namespace Ditofe::Neural
