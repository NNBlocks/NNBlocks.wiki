#NNBlocks User Guide

The NNBlocks framework and this guide are currently under heavy development.

This guide will try to cover all of NNBlock's architecture, implemented Models and how someone can extend the framework.

For suggestions about the framework, please [open an issue](https://github.com/NNBlocks/NNBlocks/issues/new).

###Table of Contents

1. [Introduction](#introduction)
2. [Installing](#installing)
3. [Models](#models)
  1. [The Model Class](#the-model-class)
  2. [Connecting Models](#connecting-models)
  3. [The CustomModel](#the-custommodel)
  4. [Reading Models Documentation](#reading-models-documentation)
4. [Trainers](#trainers)
5. [The TrainSupervisor](#the-trainsupervisor)
  1. [Using the TrainSupervisor with Default Options](#using-the-trainsupervisor-with-default-options)
  2. [Custom Procedures](#custom-procedures)
6. [Neural Network Models](#neural-network-models)
  1. [The Standard Models](#the-standard-models)
  2. [The RecursiveNeuralNetwork](#the-recursiveneuralnetwork)
  3. [The RecurrentNeuralNetwork](#the-recurrentneuralnetwork)
7. [Other Utilities](#other-utilities)

##Introduction

NNBlocks is a framework born from the need to build neural models for the task of semantic compositionality. The problem with other Deep Learning frameworks is that they are not flexible enough to build the newest linguistics neural models available. NNBlocks tries to take care of this problem by providing a very flexible set of "blocks" and the means to connect them in order to build any kind of neural network architecture.

NNBlocks also tries to implement the latest advances of Artificial Neural Networks research. This way these techniques are promptly available to the linguistics community, even if they are not already used in the area.

In theory NNBlocks can be used in any kind of task, but the development of the framework will always favor the linguistics tasks needs over others. Because of this, a lot of the "blocks" already implemented seem to be made to operate on word vectors. For example, all the 'insize' parameters of the Models refer to the length of the input word vectors.

##Installing

NNBlocks doesn't have any special way to be installed yet. To use NNBlocks in Unix systems, for example, one can do the following:
```sh
cd ~
git clone https://github.com/NNBlocks/NNBlocks
cd NNBlocks
export PYTHONPATH=$PYTHONPATH:`pwd`
```

Now you can simply `import nnb` in python to use NNBlocks.

If you close the terminal you will have to export the `PYTHONPATH` variable again. To make the export permanent, append it to the `.bashrc` file or equivalent.

##Models
The first thing to know about NNBlocks is how it does all of its computations. In NNBlocks we call all of the "blocks" __Models__. These Models are responsible for taking a certain number of __inputs__, applying some kind of computation and outputting a certain number of __outputs__. A Model can also have a certain number of __tunable parameters__ that will be adjusted later via gradient methods.

How these Models are made and connected between each other will be presented in this section.
####The Model Class
Now we will explain the `nnb.Model` class. If you just want to use the Models available, feel free to skip this subsection.

Every Model in NNBlocks extends the `nnb.Model` class and overrides some methods. The three main methods that should be overridden are:
#####init_options()
This method is responsible for declaring the Model's options, such as activation function, window size etc. This method should return a `nnb.utils.Options` instance filled with the wanted options.
You will normally want to mark this method as `@staticmethod` as it is not dependent on a Model instance.
Example:
```python
class FooModel(nnb.Model):
    @staticmethod
    def init_options():
        opts = nnb.utils.Options()
        opts.add(
            name='insize',
            value_type=int,
            required=True
        )
        opts.add(
            name='activation_func',
            value=nnb.activation.sigmoid
        )
f = FooModel()
#ValueError! Should specify 'insize'
f = FooModel(insize=2.5)
#ValueError! 'insize' should be of type int
f = FooModel(insize=3)
#OK!
```
If you want more information on the `nnb.utils.Options` class, please read its class documentation.
#####init_params(self)
#####apply(self, inputs)
#### Connecting Models
#### The CustomModel
#### Reading Models Documentation
##Trainers
##The TrainSupervisor
####Using the TrainSupervisor with Default Options
####Custom Procedures
##Neural Network Models
####The Standard Models
####The RecursiveNeuralNetwork
####The RecurrentNeuralNetwork
##Other Utilities