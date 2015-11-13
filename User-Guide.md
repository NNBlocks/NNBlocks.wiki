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

NNBlocks doesn't have any special way to be installed yet. To use NNBlocks in Unix systems, for example, one can first install [Theano](http://deeplearning.net/software/theano/) and, after that, do the following:
```sh
cd ~
git clone https://github.com/NNBlocks/NNBlocks
cd NNBlocks
export PYTHONPATH=$PYTHONPATH:`pwd`
```

Now you can simply `import nnb` in python to use NNBlocks.

If you close the terminal you will have to export the `PYTHONPATH` variable again. To make the export permanent, append it to the `.bashrc` file or equivalent.

If you want to use NNBlock's plotting tools, you should also install [matplotlib](http://matplotlib.org/).

##Models
The first thing to know about NNBlocks is how it does all of its computations. In NNBlocks we call all of the "blocks" __Models__. These Models are responsible for taking a certain number of __inputs__, applying some kind of computation and outputting a certain number of __outputs__. A Model can also have a certain number of __tunable parameters__ that will be adjusted later via gradient methods.

How these Models are made and connected between each other will be presented in this section.
####The Model Class
Now we will explain the `nnb.Model` class. If you just want to use the Models available, feel free to skip this subsection.

Every Model in NNBlocks extends the `nnb.Model` class and overrides some methods. The three main methods that should be overridden are:
#####init_options()
This method is responsible for declaring any wanted options for the Model, such as activation function, window size etc. This method should return a `nnb.utils.Options` instance filled with the wanted options.
You will normally want to mark this method as `@staticmethod` as it is not dependent on a Model instance.

Example:
```python
import nnb
class FooModel(nnb.Model):
    @staticmethod
    def init_options():
        opts = nnb.utils.Options()
        opts.add(
            name='insize',
            value_type=int,
            required=True
        )
        #activation_func is not a required option
        #The default value is nnb.activation.sigmoid
        opts.add(
            name='activation_func',
            value=nnb.activation.sigmoid
        )
        return opts

f = FooModel()
#ValueError! Should specify 'insize'
f = FooModel(insize=2.5)
#ValueError! 'insize' should be of type int
f = FooModel(insize=3)
#OK!
```
If you want more information on the `nnb.utils.Options` class, please read its class documentation.
#####init_params(self)
This second method concerns the tunable parameters of the Model. These tunable parameters are often weight matrices, but they can be anything.

Since NNBlocks is built on top of Theano, these tunable parameters are instances of Theano shared variables. Please take a look at their guide to see how to create such instances. Don't worry, it's quite easy!

The `init_params(self)` method should __always__ return a list of Theano shared variables. These shared variables will be the tunable parameters of the Model. Be careful when declaring tunable parameters, because if they are not used inside the Model, NNBlocks won't be able to compile the network.

Example:
```python
import nnb
import numpy as np
import theano
class BarModel(nnb.Model):
    @staticmethod
    def init_options():
        opts = nnb.utils.Options()
        opts.add(
            name='insize',
            value_type=int,
            required=True
        )
        opts.add(
            name='outsize',
            value_type=int,
            required=True
        )
        return opts

    def init_params(self):
        insize = self.options.get('insize')
        outsize = self.options.get('outsize')

        W = np.random.uniform(size=(insize, outsize))
        W = theano.shared(value=W, name='W')

        b = np.zeros(shape=(outsize,))
        b = theano.shared(value=b, name='b')

        return [W, b]

b = BarModel(insize=10, outsize=5)
print b.params
#[W, b]
```
As we can see in this example, the `BarModel` has two parameters, `W`, a matrix, and `b`, a vector. This example also introduces two things: How to access the filled `nnb.utils.Options` instance declared at the `init_options()` method and how to access a Model's tunable parameters.

This example is not practical yet, since `BarModel` doesn't do any computations. The next method will address this.
#####apply(self, inputs)
This method is responsible for actually doing any computations. Be aware that everything inside this method must be handled using Theano variables. Again, please refer to their guide on how to handle these variables. Normally this is done in the same way as dealing with numpy ndarrays, but you should be aware that you are always dealing with Theano variables, not ndarrays.

The `inputs` parameter of this method will always be a list of Theano variables. These variables are the Model's inputs. One should always check the number and `ndim` property of these inputs and raise an appropriate Error if they don't conform to the expected input. We check only the `ndim` property because we are not able to determine the complete shape of the input when this method is called.

The `apply(self, inputs)` method should __always__ return a list of Theano variables. These variables are the wanted computation for the Model. This may sound confusing if you are not familiar with Theano, but the example will show that this is not confusing at all.

Example:
```python
import nnb
import numpy as np
import theano
class SimplePerceptronLayer(nnb.Model):
    @staticmethod
    def init_options():
        opts = nnb.utils.Options()
        opts.add(
            name='insize',
            value_type=int,
            required=True
        )
        opts.add(
            name='outsize',
            value_type=int,
            required=True
        )
        return opts

    def init_params(self):
        insize = self.options.get('insize')
        outsize = self.options.get('outsize')

        W = np.random.uniform(size=(insize, outsize))
        W = theano.shared(value=W, name='W')

        b = np.zeros(shape=(outsize,))
        b = theano.shared(value=b, name='b')

        return [W, b]

    def apply(self, inputs):
        if len(inputs) != 1 or inputs[0].ndim != 2:
            raise ValueError("Invalid inputs: {0}".format(inputs))
        W = self.params[0]
        b = self.params[1]
        x = inputs[0]

        return nnb.activation.sigmoid(x.dot(W) + b)
```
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