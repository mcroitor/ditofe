#ifndef NEURAL_NETWORK_HPP
#define NEURAL_NETWORK_HPP

#include "neural_layer.hpp"
#include <vector>
#include <string>
#include <stdexcept>

namespace Ditofe::Neural {

    /**
     * @brief Feed-forward neural network for multi-class classification.
     * @details
     * Uses softmax output activation and cross-entropy loss.
     * Supports SGD-based training via TrainSample / TrainBatch.
     * Serialization uses jsoncpp via Save() / Load().
     */
    class Network {
    private:
        std::vector<Layer> _layers;

        static float _softmaxElement(float logit, float maxLogit);
        static std::vector<float> _softmax(const std::vector<float>& logits);
        static float _crossEntropyLoss(const std::vector<float>& proba, int targetClass);
        static int _argMax(const std::vector<float>& values);

        struct TrainSampleResult {
            float loss;
            int predictedClass;
        };

        TrainSampleResult _trainSampleInternal(const std::vector<float>& input,
                                               int targetClass, float learningRate,
                                               bool applyGradients = true);

    public:
        Network() = default;

        /**
         * @brief Appends a layer to the network.
         * @param layer Layer to add; its inputSize must match the previous layer's outputSize.
         * @throws std::invalid_argument on size mismatch.
         */
        void AddLayer(const Layer& layer);

        /**
         * @brief Runs the forward pass through all layers.
         * @param input Raw input vector.
         * @return Raw logit vector (pre-softmax).
         */
        std::vector<float> Forward(const std::vector<float>& input);

        /**
         * @brief Runs forward pass and applies softmax.
         * @param input Raw input vector.
         * @return Probability distribution over classes.
         */
        std::vector<float> PredictProba(const std::vector<float>& input);

        /**
         * @brief Returns the index of the most probable class.
         * @param input Raw input vector.
         * @return Predicted class index.
         */
        int PredictClass(const std::vector<float>& input);

        /**
         * @brief Trains on a single sample with SGD and returns the loss.
         * @param input Raw input vector.
         * @param targetClass Ground-truth class index.
         * @param learningRate Learning rate (must be > 0).
         * @return Cross-entropy loss for this sample.
         */
        float TrainSample(const std::vector<float>& input, int targetClass, float learningRate);

        /** @brief Aggregated metrics for a batch operation. */
        struct BatchMetrics {
            float loss;      ///< Mean cross-entropy loss.
            float accuracy;  ///< Fraction of correctly classified samples.
            int   samples;   ///< Total number of samples processed.
        };

        /**
         * @brief Trains on a batch of samples with SGD.
         * @param inputs Vector of input vectors.
         * @param targets Vector of ground-truth class indices.
         * @param learningRate Learning rate (must be > 0).
         * @return Aggregated BatchMetrics over the batch.
         */
        BatchMetrics TrainBatch(const std::vector<std::vector<float>>& inputs,
                                const std::vector<int>& targets,
                                float learningRate);

        /**
         * @brief Evaluates the network on a dataset without updating weights.
         * @param inputs Vector of input vectors.
         * @param targets Vector of ground-truth class indices.
         * @return Aggregated BatchMetrics over the dataset.
         */
        BatchMetrics Evaluate(const std::vector<std::vector<float>>& inputs,
                              const std::vector<int>& targets);

        /**
         * @brief Returns the input size expected by the first layer.
         * @return Input dimension.
         * @throws std::runtime_error if the network has no layers.
         */
        int GetInputSize() const;

        /**
         * @brief Returns the output size of the last layer.
         * @return Output dimension (number of classes).
         * @throws std::runtime_error if the network has no layers.
         */
        int GetOutputSize() const;

        /** @return Read-only view of the layer vector. */
        const std::vector<Layer>& GetLayers() const { return _layers; }

        /**
         * @brief Serializes the network to a compact JSON string.
         * @return JSON string with fields: version, layers.
         */
        std::string ToJson() const;

        /**
         * @brief Deserializes a network from a JSON string produced by ToJson().
         * @param jsonStr Source JSON string.
         * @return Reconstructed Network.
         * @throws std::runtime_error on parse or validation failure.
         */
        static Network FromJson(const std::string& jsonStr);

        /**
         * @brief Saves the network to a JSON file.
         * @param path Destination file path.
         * @throws std::runtime_error if the file cannot be opened.
         */
        void Save(const std::string& path) const;

        /**
         * @brief Loads a network from a JSON file written by Save().
         * @param path Source file path.
         * @return Reconstructed Network.
         * @throws std::runtime_error if the file cannot be opened or parsed.
         */
        static Network Load(const std::string& path);
    };

} // namespace Ditofe::Neural

#endif // NEURAL_NETWORK_HPP
