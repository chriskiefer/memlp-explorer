#include <iostream>
#include "memlp/MLP.h"
#include "memlp/ReplayMemory.hpp"

void regression() {
    const std::vector<ACTIVATION_FUNCTIONS> activfuncs = {
        RELU, RELU, TANH
    };

    std::vector<size_t> layers_nodes = {
        1,
        12, 12,
        1
    };


    MLP<float> net (
        layers_nodes,
        activfuncs,
        loss::LOSS_MSE,
        false,
        0
    );
    net.InitXavier();

    //old training vs minibatch
    std::vector<std::vector<float>> X;
    std::vector<std::vector<float>> Y;
    float N=32;
    auto func = [](float x) {
        return (x*x*x * 0.1f) + (x*x * 0.3f) + (-0.1*x) -0.3f;
    };
    for(float i = 0; i < N; i++) {
        float x = (i/N*2.f) -1.f;
        X.push_back({x});
        Y.push_back({func(x) }); //linear
    }


    // net.Train({X, Y}, 0.001, 10000, 0.00001);   
    net.TrainBatch({X, Y}, 0.001, 10000, 16, 0.00001);   
    
    float err=0;
    for(size_t i = 0; i < N; i++) {
        float x = rand() / (float)RAND_MAX * 2.f -1.f;
        std::vector<float> input = {x};
        std::vector<float> output;
        net.GetOutput(input, &output);
        printf("%f\t", output[0]);
        float diff = (output[0] - func(x));
        err += diff * diff;
    }
    printf("\n\nErr: %f\n", err / N);

}

struct trainRLDDPGItem {
    std::vector<float> state ;
    std::vector<float> action;
    float reward;
    std::vector<float> nextState;
};

void ddpg() {

    size_t stateSize = 1; 

    size_t actionSize = 1;

    const std::vector<ACTIVATION_FUNCTIONS> actor_activfuncs = {
        RELU, SIGMOID
    };

    const std::vector<ACTIVATION_FUNCTIONS> critic_activfuncs = {
        RELU, RELU, RELU, LINEAR
    };


    std::vector<size_t> actor_layers_nodes = {
        stateSize,
        16,
        actionSize
    };

    std::vector<size_t> critic_layers_nodes = {
        stateSize + actionSize,
        16, 16,16,
        1
    };

    std::vector<float> criticInput,actorControlInput;
    criticInput.resize(critic_layers_nodes[0]);
    actorControlInput.resize(actor_layers_nodes[0]);

    //init networks
    MLP<float> actor (
        actor_layers_nodes,
        actor_activfuncs,
        loss::LOSS_MSE,
        0,
        0
    );

    MLP<float> actorTarget  (
        actor_layers_nodes,
        actor_activfuncs,
        loss::LOSS_MSE,
        0,
        0
    );

    MLP<float> critic (
        critic_layers_nodes,
        critic_activfuncs,
        loss::LOSS_MSE,
        0,
        0
    );
    MLP<float> criticTarget (
        critic_layers_nodes,
        critic_activfuncs,
        loss::LOSS_MSE,
        0,
        0
    );

    // actor.InitXavier();
    // actorTarget.InitXavier();
    critic.InitXavier();
    criticTarget.InitXavier();

    float rewardScale = 1.f; // Default reward scale

    // randomiseTheActor();
    // randomiseTheCritic();

    // Memory limit
    ReplayMemory<trainRLDDPGItem> replayMem;
    replayMem.setMemoryLimit(64);

    // // fill up some experiences
    // {
    // trainRLItem item;
    // item.state = {0,0,0};
    // item.action = {1};
    // item.reward = 1 * rewardScale;
    // item.nextState = item.state;
    // replayMem.add(item, 0);
    // }
    // {
    // trainRLItem item;
    // item.state = {0,0,0};
    // item.action = {0};
    // item.reward = -1 * rewardScale;
    // item.nextState = item.state;
    // replayMem.add(item, 0);
    // }
    // {
    // trainRLItem item;
    // item.state = {0.8,0,0};
    // item.action = {0.2};
    // item.reward = 1 * rewardScale;
    // item.nextState = item.state;
    // replayMem.add(item, 0);
    // }
    // {
    // trainRLItem item;
    // item.state = {0.8,0,0};
    // item.action = {0.8};
    // item.reward = -1 * rewardScale;
    // item.nextState = item.state;
    // replayMem.add(item, 0);
    // }
    // {
    // trainRLItem item;
    // item.state = {0.5,0,0};
    // item.action = {0.5};
    // item.reward = 1*rewardScale;
    // item.nextState = item.state;
    // replayMem.add(item, 1);
    // }

    // {
    // trainRLItem item;
    // item.state = {0.5,0,0};
    // item.action = {0.0};
    // item.reward = -1*rewardScale;
    // item.nextState = item.state;
    // replayMem.add(item, 1);
    // }

    // {
    // trainRLItem item;
    // item.state = {1,0,0};
    // item.action = {0};
    // item.reward = 1*rewardScale;
    // item.nextState = item.state;
    // replayMem.add(item,2);
    // }
    // {
    // trainRLItem item;
    // item.state = {1,0,0};
    // item.action = {1};
    // item.reward = -1*rewardScale;
    // item.nextState = item.state;
    // replayMem.add(item,2);
    // }
    // {
    // trainRLItem item;
    // item.state = {1,0,0};
    // item.action = {0.5f};
    // item.reward = 1*rewardScale;
    // item.nextState = {0,0,0};
    // replayMem.add(item,3);
    // }
    size_t id=0;
    for(float x = 0.0f; x <= 1.0f; x += 0.05f) {
        trainRLDDPGItem good, bad;
        good.state = {x};
        good.action = {1.0f - x};  // Correct action
        good.reward = 1.0f;
        good.nextState = good.state;
        replayMem.add(good, id++);
        
        bad.state = {x};
        bad.action = {x};  // Wrong action  
        bad.reward = -1.0f;
        bad.nextState = bad.state;
        replayMem.add(bad, id++);

        // bad.state = {x};
        // bad.action = {x+0.02};  // Wrong action  
        // bad.reward = -1.0f;
        // bad.nextState = bad.state;
        // replayMem.add(bad, id++);
    }
    //optimise 
    std::vector<float> actorOutput, criticOutput;
    float discountFactor = 0.0f;
    float actorLearningRate = 1e-3;
    float criticLearningRate = 1e-2;
    float smoothingAlpha = 0.05f;
    float actorLearningRateScaled = actorLearningRate;
    float criticLearningRateScaled = criticLearningRate;


    for(size_t epoch=0; epoch < 5000; epoch++) {
        std::vector<trainRLDDPGItem> sample = replayMem.sample(8);
        if (sample.size() >0) {
            //run sample through critic target, build training set for critic net
            MLP<float>::training_pair_t ts;
            float lastCriticLoss=0.1;
            // size_t criticRounds = ceilf(lastCriticLoss * 2.f);
            for(size_t i_crit=0; i_crit < 1; i_crit++) {
                for(size_t i = 0; i < sample.size(); i++) {
                    //---calculate y
                    //--calc next-state-action pair
                    //get next action from actorTarget given next state
                    auto nextStateInput =  sample[i].nextState;
                    actorTarget.GetOutput(nextStateInput, &actorOutput);

                    //use criticTarget to estimate value of next action given next state
                    for(size_t j=0; j < stateSize; j++) {
                        criticInput[j] = sample[i].nextState[j];
                    }
                    for(size_t j=0; j < actionSize; j++) {
                        criticInput[j+stateSize] = actorOutput[j];
                    }

                    criticTarget.GetOutput(criticInput, &criticOutput);

                    //calculate expected reward
                    const float y = sample[i].reward + (discountFactor *  criticOutput[0]);
                    // Serial.printf("y[%d]: %f\n", i, y);

                    //use criticTarget to estimate value of next action given next state
                    for(size_t j=0; j < stateSize; j++) {
                        criticInput[j] = sample[i].state[j];
                    }
                    for(size_t j=0; j < actionSize; j++) {
                        criticInput[j+stateSize] = sample[i].action[j];
                    }

                    ts.first.push_back(criticInput);
                    ts.second.push_back({y});
                    // printf("Sample %zu: state=%f action=%f reward=%f  -> y=%f\n",
                    //     i,
                    //     sample[i].state[0],
                    //     sample[i].action[0],
                    //     sample[i].reward,
                    //     y
                    // );
                }
            }
            //train the critic
            float loss = critic.TrainBatch(ts, criticLearningRateScaled, 1, sample.size(), 0.f, false);
            printf("Critic loss: %f\n", loss);
            lastCriticLoss = loss;

            //update the actor
            if (epoch > 500)
            {
                //for each memory in replay memory sample, and get grads from critic
                std::vector<float> gradientLoss= {1.f};
                float sampleSizeRecr = static_cast<float>(1.f/sample.size());
                std::vector<float> accumulatedGradient(actionSize, 0.0f);

                actor.InitializeAllGradientAccumulators();
                for(size_t i = 0; i < sample.size(); i++) {
                    //use criticTarget to estimate value of next action given next state
                    for(size_t j=0; j < stateSize; j++) {
                        criticInput[j] = sample[i].state[j];
                    }
                    auto stateInput = sample[i].state;
                    actor.GetOutput(stateInput, &actorOutput);
                    printf("Actor output for state %f: %f\n", stateInput[0], actorOutput[0]);

                    // Use this fresh action for critic input
                    for(size_t j=0; j < actionSize; j++) {
                        criticInput[j+stateSize] = actorOutput[j];
                    }

                    critic.CalcGradients(criticInput, gradientLoss); // This calculates dQ/d(input to critic)

                    std::vector<float> l0Grads = critic.m_layers[0].GetGrads(); // Gradients of critic's first layer inputs
                    printf("Critic input grads: ");
                    for(size_t j=0; j < l0Grads.size(); j++) {
                        printf("%f ", l0Grads[j]);
                    }
                    printf("\n");
                    // Extract action gradients
                    std::vector<float> actionGradients(actionSize);
                    for(size_t j = 0; j < actionSize; j++) {
                        actionGradients[j] = l0Grads[j+stateSize];
                        // float max_grad = 1.0f;
                        // if(actionGradients[j] > max_grad) actionGradients[j] = max_grad;
                        // if(actionGradients[j] < -max_grad) actionGradients[j] = -max_grad;
                                            
                        accumulatedGradient[j] += actionGradients[j];
                    }
                    printf("Action gradients: ");
                    for(size_t j=0; j < actionGradients.size(); j++) {
                        printf("%f ", actionGradients[j]);
                    }
                    printf("\n");

                    // Apply gradients for this specific state
                    actor.AccumulatePolicyGradient(stateInput, actionGradients);
                    // actor.ApplyPolicyGradient(stateInput, actionGradients, actorLearningRateScaled * sampleSizeRecr);


                }
                actor.ApplyAllAccumulatedGradients(actorLearningRateScaled, sampleSizeRecr);

                float gradNorm = 0.0f;
                for(auto& g : accumulatedGradient) {
                    gradNorm += g * g;
                }
                gradNorm = sqrtf(gradNorm);
                actorTarget.SmoothUpdateWeights(&actor, smoothingAlpha);
            }


            // soft update the target networks
            criticTarget.SmoothUpdateWeights(&critic, smoothingAlpha);
        }

        printf("Epoch %zu complete\n", epoch);
        float N=10;
        for(float i=0; i <= N; i+=2) {
            actorControlInput = { (float(i)/N)};
            actor.GetOutput(actorControlInput, &actorOutput); // Use member actorOutput
            printf("State: %f -> Action: %f\n",
                actorControlInput[0],
                actorOutput[0]
            );
        }
    }
}
struct trainStatelessRLItem {
    std::vector<float> input ;
    std::vector<float> action;
    float reward;
};

void statelessRL() {

    size_t stateSize = 1; 

    size_t actionSize = 1;

    const std::vector<ACTIVATION_FUNCTIONS> activfuncs = {
        RELU, RELU, RELU, LINEAR
    };



    std::vector<size_t> layers_nodes = {
        stateSize,
        16, 16, 16,
        actionSize
    };


    std::vector<float> controlInput;
    controlInput.resize(layers_nodes[0]);

    //init networks
    MLP<float> synthMapping (
        layers_nodes,
        activfuncs,
        loss::LOSS_MSE,
        0,
        0
    );

    synthMapping.InitXavier();

    float rewardScale = 1.f; // Default reward scale

    // Memory limit
    ReplayMemory<trainStatelessRLItem> replayMem;
    replayMem.setMemoryLimit(20);

    size_t id=0;
    for(float x = 0.0f; x <= 1.0f; x += 0.05f) {
        trainStatelessRLItem good, bad;
        good.input = {x};
        good.action = {sinf(x)};  // Correct action
        good.reward = 1.0f;
        replayMem.add(good, id++);
        
        bad.input = {x};
        bad.action = {sinf(x) + 0.1};  // Wrong action  
        bad.reward = -1.0f;
        replayMem.add(bad, id++);

    }
    //optimise 
    std::vector<float> mappingOutput;
    float learningRate = 1e-3;
    float learningRateScaled = learningRate;


    for(size_t epoch=0; epoch < 10000; epoch++) {
        std::vector<trainStatelessRLItem> sample = replayMem.sample(4);
        if (sample.size() >0) {
            MLP<float>::training_pair_t ts;
            //positive examples
            for(size_t i = 0; i < sample.size(); i++) {
                if (sample[i].reward > 0) {
                    ts.first.push_back(sample[i].input);
                    ts.second.push_back(sample[i].action);
                }
            }
            //train the critic
            float loss = synthMapping.TrainBatch(ts, learningRateScaled, 1, sample.size(), 0.f, false);
            // printf("Critic loss: %f\n", loss);
            //negative examples
            for(size_t i = 0; i < sample.size(); i++) {
                if (sample[i].reward < 0) {
                    ts.first.push_back(sample[i].input);
                    ts.second.push_back(sample[i].action);
                }
            }
            //train the critic
            loss = synthMapping.TrainBatch(ts, learningRateScaled * -0.1, 1, sample.size(), 0.f, false);
            // printf("Critic -ve loss: %f\n", loss);
        }

    }

    // printf("Epoch %zu complete\n", epoch);
    float N=10;
    for(float i=0; i <= N; i+=2) {
        controlInput = { (float(i)/N)};
        synthMapping.GetOutput(controlInput, &mappingOutput); 
        printf("State: %f -> Action: %f\n",
            controlInput[0],
            mappingOutput[0]
        );
    }
}

int main()
{
    std::cout << "MEMLP Explorer\n"<< std::endl;
    // regression();
    // ddpg();
    statelessRL();

}