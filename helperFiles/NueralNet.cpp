#include <iostream>
#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <cassert>

class NueralNet{
public:
    std::vector<Eigen::VectorXf> Z;
    std::vector<Eigen::VectorXf> nodes; //contains input layer
    std::vector<Eigen::MatrixXf> weights;
    std::vector<Eigen::VectorXf> biases;
    float learningRate;

    //backprop
    Eigen::Matrix<float, Eigen::Dynamic, 1> dC_dY;
    int numCorrect = 0;
    int totalNum = 0;

    NueralNet(std::vector<int> layerArchitecture, float learningRate=0.01){
        assert(layerArchitecture.size() > 1);
        this->learningRate = learningRate;
        
        //Initialize input layer
        for (int num : layerArchitecture){
            Eigen::VectorXf input(num);
            input.setZero();
            this->nodes.push_back(input);
        }
        
        
        for (int i = 1; i < layerArchitecture.size(); i++){
            int num = layerArchitecture.at(i);

            //Initialize Bias vectors
            Eigen::VectorXf layerBias(num);
            layerBias.setZero();
            this->biases.push_back(layerBias);

            //Initialize weight matrices. Use He initialization for ReLu
            Eigen::MatrixXf layerWeight(num, layerArchitecture.at(i - 1));
            this->weights.push_back(layerWeight);

            //Initialize the layer nodes
            Eigen::VectorXf preNode(num);
            preNode.setZero();
            this->Z.push_back(preNode);
        }

        this->HeInitialize();
        this->dC_dY.setZero(this->nodes.back().size(), 1);
    }

    void HeInitialize(){ // A type of initialization for weights in ReLu networks
        for (int i = 0; i < this->weights.size(); i++){
            float HeValue = sqrt(6.f/static_cast<float>(this->weights.at(i).cols()));

            this->weights.at(i).setRandom();
            this->weights.at(i) *= HeValue;
        }
    }

    static float sigmoid(float x){
        return 1 / (1 + exp(-x));
    }

    static float reLu(float x){
        if (x > 0){
            return x;
        } 
        else{
            return 0.f;
        }
    }

    static Eigen::VectorXf sigmoid(Eigen::VectorXf x){
        return 1.f / (1.f + (-x.array()).exp());
    }

    static Eigen::VectorXf reLu(Eigen::VectorXf x){
        return x.array().max(0.f);
    }

    void print(){
        std::cout << "-------------Printing Network----------------\n";
        std::cout << "Inputs: " << this->nodes.at(0).size() << "\n"; 
        std::cout << "Learning: " << this->learningRate << "\n\n";
        
        for (Eigen::MatrixXf weight : this->weights){
            std::cout << "weight:\n"<< weight << "\n";
        }

        std::cout << "\n\n";

        for (Eigen::VectorXf bias : this->biases){
            std::cout << "Bias:\n" << bias << "\n";
        }

        std::cout << "\n\n";

        for (Eigen::MatrixXf node : this->nodes){
            std::cout << "Node:\n" << node << "\n";
        }
        std::cout << "---------------------------------------\n\n";
    }
    
    float getAccuracy(){
        return static_cast<float>(this->numCorrect)/static_cast<float>(this->totalNum);
    }
    void resetAccuracy(){
        this->numCorrect = 0;
        this->totalNum = 0;
    }

    void forwardPropogate(std::vector<uint8_t> input, std::vector<uint8_t> answer, uint8_t num){
        //Normalize input data
        assert(input.size() == this->nodes.at(0).size());
        Eigen::Map<Eigen::Vector<uint8_t, Eigen::Dynamic>> mapped(input.data(), input.size());
        this->nodes.at(0) = mapped.cast<float>() / 255.f;

        //Forward
        for (int i = 0; i < this->Z.size(); i++){
            this->Z.at(i) = this->weights.at(i) * this->nodes.at(i) + this->biases.at(i);

            //std::cout << "Pre:\n" << this->Z.at(i) << "\n";

            if (i == this->Z.size() - 1){
                this->nodes.at(i+1) = sigmoid(this->Z.at(i));
            }
            else{
                this->nodes.at(i+1) = reLu(this->Z.at(i));
            }

            //std::cout << "Activated:\n" << this->nodes.at(i+1) << "\n";
        }

        assert(answer.size() == this->nodes.back().size());
        Eigen::Map<Eigen::Vector<uint8_t, Eigen::Dynamic>> mappedAns(answer.data(), answer.size());

        //Eigen::Matrix<float, Eigen::Dynamic, 1> CostVector = (this->nodes.back() - mappedAns.cast<float>()).array().square();
        //auto Cost = CostVector.colwise().sum();
        //std::cout << "Cost: " << Cost << "\n";

        Eigen::Matrix<float, Eigen::Dynamic, 1> a = 2.f * (this->nodes.back() - mappedAns.cast<float>());
        this->dC_dY += a;

        
        Eigen::Index predicted;
        this->nodes.back().maxCoeff(&predicted);
        //std::cout << "Predicted: " << predicted << "\n";
        this->totalNum += 1;
        if (predicted == num){
            this->numCorrect += 1;
        }
        
    }
    //overload method that just applies the network
    int forwardPropogate(std::vector<uint8_t> input){
        //Normalize input data
        assert(input.size() == this->nodes.at(0).size());
        Eigen::Map<Eigen::Vector<uint8_t, Eigen::Dynamic>> mapped(input.data(), input.size());
        this->nodes.at(0) = mapped.cast<float>() / 255.f;

        //Forward
        for (int i = 0; i < this->Z.size(); i++){
            this->Z.at(i) = this->weights.at(i) * this->nodes.at(i) + this->biases.at(i);

            //std::cout << "Pre:\n" << this->Z.at(i) << "\n";

            if (i == this->Z.size() - 1){
                this->nodes.at(i+1) = sigmoid(this->Z.at(i));
            }
            else{
                this->nodes.at(i+1) = reLu(this->Z.at(i));
            }

            //std::cout << "Activated:\n" << this->nodes.at(i+1) << "\n";
        }

        //return the output
        Eigen::Index predicted;
        this->nodes.back().maxCoeff(&predicted);
        return predicted;
        
    }

    void backPropogate(){
        //std::cout << "BATCH COMPLETE\n";
         
        Eigen::Matrix<float, Eigen::Dynamic, 1> dY_dZ = this->nodes.back().array()*(1.f - this->nodes.back().array());
        Eigen::Matrix<float, Eigen::Dynamic, 1> runningDelta = this->dC_dY.array() * dY_dZ.array();
        Eigen::MatrixXf dC_dW = runningDelta * this->nodes.at(this->nodes.size() - 2).transpose();
    
        std::vector<Eigen::MatrixXf> weightDelta;
        std::vector<Eigen::VectorXf> biasDelta;
     

        weightDelta.push_back(-1.f * this->learningRate * dC_dW); 
        biasDelta.push_back(-1.f * this->learningRate * runningDelta);
   
        for (int i = Z.size()-2; i >= 0; i--){
            runningDelta = (this->weights.at(i+1).transpose() * runningDelta).array() * (Z.at(i).array() > 0.0f).cast<float>();
            dC_dW = runningDelta * this->nodes.at(i).transpose();

            weightDelta.push_back(-1.f * this->learningRate * dC_dW); 
            biasDelta.push_back(-1.f * this->learningRate * runningDelta);
        }
     
        for (int i = 0, j = weights.size() - 1; i < this->weights.size(); i++, j--){
            // apply changes to the weights and biases
            this->weights.at(j) += weightDelta.at(i);
            this->biases.at(j) += biasDelta.at(i);
        }

        this->dC_dY.setZero(this->nodes.back().size(), 1);
    }
};