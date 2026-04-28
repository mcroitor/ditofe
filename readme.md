# ditofe - chess diagram detector in C++

A tool _ditofe_ is a simple neural network-based chess diagram detector implemented in C++. It can be used to scan chess diagram and to extract the position of pieces on the board in EPD format.

## Tools

- **prepare**: Preprocesses chess diagram images and generates training data.
- **train**: Trains a neural network model on the prepared data.
- **test**: Evaluates the trained model on a test dataset.
- **ditofe**: Main application that takes a chess diagram image and outputs the detected position in EPD format.

## Dependency

- C++17 compatible compiler
- libpng
- libjpeg-turbo (implemented but not used)
- jsoncpp

## Build

```bash
git clone https://github.com/mcroitor/ditofe.git
cd ditofe
make
```

## Usage

### 1. Prepare training data

Create `input` directory and place chess diagram images there in PNG format. For each diagram create a corresponding FEN file with the same name but `.fen` extension containing the position of pieces on the board.

Run the prepare tool to preprocess the images and generate training data:

```bash
./bin/prepare
```

### 2. Train the model

Run the train tool to train the neural network model on the prepared data:

```bash
./bin/train
```

The trained model will be saved in the `models` directory as `network_light.json` and `network_dark.json`.

### 3. Test the model

Run the test tool to evaluate the trained model on a test dataset:

```bash
./bin/test
```

Application will output accuracy metrics for piece detection.

### 4. Use the ditofe tool

Run the ditofe tool to detect pieces from a chess diagram image:

```bash
./bin/ditofe --image path/to/diagram.png
```

The tool will output the detected position in EPD format.
