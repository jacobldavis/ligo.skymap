# JAX Bayestar

This code directory contains a JAX implementation of BAYESTAR for GPU acceleration.

See the [paper](https://iopscience.iop.org/article/10.1088/1538-3873/aeb97b) here for more information about the GPU version.

Runtimes are as follows, where the CPU results are on a Dell PowerEdge C6420 system with two Intel Xeon Gold 6136 @ 3.00 GHz CPUs with hyperthreading enabled for 48 hardware threads. The GPU results are on an RTX 4070 Ti SUPER.

Since the paper has been released, we've optimized the performance to around .1 seconds. To run the JAX code, include --enable-jax in the bayestar-localize-coincs command. JAX recompiles the localization function for each unique set of input shapes. The --jax-padding max option requires little recompilation, using one compiled version of the JAX code under a mask, whereas the --jax-padding bucket option may recompile localizations more often under different buckets of parameters rounded up to 64 for improved performance. Bucket is suited for offline analysis, while max is recommended for online service.

![runtimes](./benchmark.svg)
