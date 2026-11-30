"""Layer-derived parameters/MAC accounting; not an end-to-end runtime GPU profiler."""
import numpy as np
from tensorflow.keras import layers as L

def model_complexity(model):
    params=int(model.count_params())
    trainable=int(sum(np.prod(v.shape) for v in model.trainable_weights))
    macs=0;activation_bytes=0
    for layer in model.layers:
        outputs=layer.output if isinstance(layer.output,(list,tuple)) else [layer.output]
        for t in outputs:
            shape=tuple(t.shape)[1:]
            if all(n is not None for n in shape):
                activation_bytes+=int(np.prod(shape))*4
        if isinstance(layer,L.Conv2D):
            h,w,c=map(int,layer.output.shape[1:])
            kh,kw=layer.kernel_size
            ci=int(layer.input.shape[-1])
            macs+=int(h*w*c*kh*kw*ci/layer.groups)
        elif isinstance(layer,L.Dense):
            out_shape=tuple(layer.output.shape)[1:]
            macs+=int(np.prod(out_shape))*int(layer.input.shape[-1])
    return dict(parameters=params,trainable_parameters=trainable,nontrainable_parameters=params-trainable,
                parameters_m=params/1e6,conv_dense_macs=macs,conv_dense_gflops=2*macs/1e9,
                weight_mib_float32=params*4/2**20,activation_sum_mib_float32=activation_bytes/2**20,
                complexity_note="Conv2D and Dense MACs, 2 FLOPs/MAC; BN, interpolation, activations, pooling excluded. Activation sum is not measured peak memory.")
