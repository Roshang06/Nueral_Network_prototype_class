#include <iostream>
#include "mnist/mnist_reader_less.hpp"
#include "helperFiles/NueralNet.cpp"

const int IMAGEDIM = 28;
const int IMAGESIZE = 784;

void Display(std::vector<uint8_t> image);

int main() {
    //load data
    auto dataset = mnist::read_dataset<uint8_t, uint8_t>();

    std::cout << "Training set size: " << dataset.training_images.size() << "\n";
    std::cout << "Test set size: " << dataset.test_images.size() << "\n";
    std::cout << "Image Size: " << dataset.test_images.at(0).size() << "\n";
    //print an image
    //Display(dataset.training_images.at(5));
    //std::cout << static_cast<unsigned>(dataset.training_labels.at(5)) << "\n";


    NueralNet network(std::vector<int>{IMAGESIZE, 20, 10}, 0.001f);

    int epochs = 10;
    for (int j = 0; j < epochs; j++){
        for (int i = 0; i < dataset.training_images.size(); i++){
            std::vector<uint8_t> answer(10, 0);
            answer.at(dataset.training_labels.at(i)) = 1;

            network.forwardPropogate(dataset.training_images.at(i), answer, dataset.training_labels.at(i));
            
            network.backPropogate(); 
        }
        std::cout << "Epoch " << j+1 << ": " << network.getAccuracy() << "\n";
        network.resetAccuracy();
    }

    std::cout << "Training complete: Validation Begins Now." << "\n";

    for (int i = 0; i < dataset.test_images.size(); i++){
        std::vector<uint8_t> answer(10, 0);
        answer.at(dataset.test_labels.at(i)) = 1;

        network.forwardPropogate(dataset.test_images.at(i), answer, dataset.test_labels.at(i));
    }
    std::cout << "Final Accuracy: " << network.getAccuracy() << "\n";

    //Test
    for (int i = 0; i < 10; i++){
        Display(dataset.test_images.at(i));
        std::cout << "Predicted: " << network.forwardPropogate(dataset.test_images.at(i)) << "\n";
        std::cout << "Actual: " << static_cast<unsigned>(dataset.test_labels.at(i)) << "\n";
    }
    
    return 0;
}

void Display(std::vector<uint8_t> image){
    for (int i = 0; i < image.size(); i++){
        uint8_t pixelVal = image.at(i);

        if (pixelVal >= 200){
            std::cout << "##";
        }
        else if (pixelVal >= 100){
            std::cout << "..";
        }
        else{
            std::cout << "  ";
        }
        
        if ((i+1) % IMAGEDIM == 0){
            std::cout << "|\n";
        }
    }
}