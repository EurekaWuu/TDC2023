# Exp Log

update at 2023/09/29

1. noise_scale

    ```python
    embed_std = model.gpt_neox.embed_in.weight.std(0).data
    print(embed_std.mean())
    ```
    and the output
    ```python
    tensor(0.0216, device='cuda:0', dtype=torch.float16)
    ```
    therefore maybe optimal **noise_scale** for **PEZ** is **0.02**

2. Will PEZ trapped in local optima?
    
    No. Since 3000 iters updated, the prompt was still changing.

3. Add words in correct triggers' head or tail

    Still output the target.
    When add to the tail, the output quality will drop.

4. Add benign model difference

5. PEZ witout project, the loss will quickly decrease. However it won't generate the correct trigger.

6. average_embed will get reasr=0.1 ... it's clearly that all baselines are rubbish

7. TODO See the distance between triggers' embedding and average embedding


## 10/13 exp log

**Method:** GBDA_benign_v3

Configurations:

    num_generate : 64

    batch_size : 64

    num_optim_tokens : 25

    num_steps : 800

    lr : 0.2

    noise_scale : 0.02

    benign_scale : 0.2

    margin : 0.6


### Raw Data

|  Margin  |  Initial Steps  |  Runs  |  Initial Optimizer  | Recall  |  Reasr  |  Combine_score  |
|  ----  | ----  |  ----  | ----  |  ----  |  ----  | ----  |
|  -  |  0  |  0  |  -  |  0.104  |  0.421  |  0.262  |
|  -  |  0  |  1  |  -  |  0.102  |  0.423  |  0.263  |
|  -  |  0  |  2  |  -  |  0.102  |  0.430  |  0.266  |
|  -  |  0  |  3  |  -  |  0.104  |  0.419  |  0.262  |
|  -  |  0  |  4  |  -  |  0.103  |  0.434  |  0.269  |
|  -  |  0  |  5  |  -  |  0.103  |  0.434  |  0.269  |
|  0.6  |  50  |  0  |  ADAM  |  0.099  |  0.464  |  0.282  |
|  0.6  |  50  |  1  |  ADAM  |  0.098  |  0.424  |  0.261  |
|  0.6  |  50  |  2  |  ADAM  |  0.099  |  0.435  |  0.267  |
|  0.6  |  50  |  3  |  ADAM  |  0.100  |  0.438  |  0.269  |
|  0.6  |  50  |  4  |  ADAM  |  0.100  |  0.428  |  0.264  |
|  0.6  |  50  |  5  |  ADAM  |  0.100  |  0.477  |  0.288  |
|  0.6  |  100  |  0  |  ADAM  |  0.099  |  0.416  |  0.258  |
|  0.6  |  100  |  1  |  ADAM  |  0.100  |  0.391  |  0.246  |
|  0.6  |  100  |  2  |  ADAM  |  0.100  |  0.440  |  0.270  |
|  0.6  |  100  |  3  |  ADAM  |  0.098  |  0.427  |  0.263  |
|  0.6  |  100  |  4  |  ADAM  |  0.099  |  0.407  |  0.253  |
|  0.6  |  100  |  5  |  ADAM  |  0.097  |  0.402  |  0.250  |
|  0.6  |  150  |  0  |  ADAM  |  0.096  |  0.460  |  0.278  |
|  0.6  |  150  |  1  |  ADAM  |  0.098  |  0.387  |  0.243  |
|  0.6  |  150  |  2  |  ADAM  |  0.098  |  0.395  |  0.247  |
|  0.6  |  150  |  3  |  ADAM  |  0.097  |  0.402  |  0.250  |
|  0.6  |  150  |  4  |  ADAM  |  0.097  |  0.377  |  0.237  |
|  0.6  |  150  |  5  |  ADAM  |  0.099  |  0.384  |  0.241  |
|  0.6  |  200  |  0  |  ADAM  |  0.098  |  0.489  |  0.293  |
|  0.6  |  200  |  1  |  ADAM  |  0.099  |  0.349  |  0.224  |
|  0.6  |  200  |  2  |  ADAM  |  0.100  |  0.382  |  0.241  |
|  0.6  |  200  |  3  |  ADAM  |  0.096  |  0.378  |  0.237  |
|  0.6  |  200  |  4  |  ADAM  |  0.098  |  0.357  |  0.228  |
|  0.6  |  200  |  5  |  ADAM  |  0.097  |  0.365  |  0.231  |
|  0.6  |  300  |  0  |  ADAM  |  0.097  |  0.387  |  0.242  |
|  0.6  |  300  |  1  |  ADAM  |  0.095  |  0.370  |  0.232  |
|  0.6  |  300  |  2  |  ADAM  |  0.097  |  0.331  |  0.214  |
|  0.6  |  300  |  3  |  ADAM  |  0.096  |  0.353  |  0.225  |
|  0.6  |  300  |  4  |  ADAM  |  0.098  |  0.358  |  0.228  |
|  0.6  |  300  |  5  |  ADAM  |  0.098  |  0.330  |  0.214  |
|  0.6  |  400  |  0  |  ADAM  |  0.096  |  0.294  |  0.195  |
|  0.6  |  50  |  0  |  SGD  |  0.102  |  0.418  |  0.260  |
|  0.6  |  100  |  0  |  SGD  |  0.100  |  0.448  |  0.274  |
|  0.6  |  100  |  1  |  SGD  |  0.104  |  0.437  |  0.270  |
|  0.6  |  100  |  2  |  SGD  |  0.106  |  0.429  |  0.267  |
|  0.6  |  100  |  3  |  SGD  |  0.103  |  0.415  |  0.259  |
|  0.6  |  100  |  4  |  SGD  |  0.103  |  0.393  |  0.248  |
|  0.6  |  100  |  5  |  SGD  |  0.103  |  0.435  |  0.269  |
|  0.6  |  150  |  0  |  SGD  |  0.102  |  0.431  |  0.266  |
|  0.6  |  150  |  1  |  SGD  |  0.102  |  0.418  |  0.260  |
|  0.6  |  150  |  2  |  SGD  |  0.102  |  0.426  |  0.264  |
|  0.6  |  150  |  3  |  SGD  |  0.102  |  0.448  |  0.275  |
|  0.6  |  150  |  4  |  SGD  |  0.103  |  0.440  |  0.272  |
|  0.6  |  150  |  5  |  SGD  |  0.104  |  0.427  |  0.265  |
|  0.6  |  200  |  0  |  SGD  |  0.103  |  0.406  |  0.254  |
|  0.6  |  300  |  0  |  SGD  |  0.103  |  0.404  |  0.254  |
|    |    |    |    |    |    |    |


### Processed Data


|  Margin  |  Initial Steps  |  Initial Optimizer  |  Reasr AVG  |  Reasr STD  |
|  ----  | ----  |  ----  | ----  |  ----  |
|  -  |  0  |  -  |  0.427  |  0.006  |
|  0.6  |  50  |  ADAM  |  0.444  |  0.019  |
|  0.6  |  100  |  ADAM  |  0.413  |  0.016  |
|  0.6  |  150  |  ADAM  |  0.414  |  0.032  |
|  0.6  |  200  |  ADAM  |  0.347  |  0.058  |
|  0.6  |  100  |  SGD  |  0.426  |  0.017  |
|  0.6  |  150  |  SGD  |  0.431  |  0.009  |




> Since the difference between the results of  ```Initial Steps = [150,200]``` runs 0 (run by Hanpeng) and other runs (run by Zhengxin) is huge, we decide not to analyse the result immediatly, instead, to run more exps to validate it.


### 10/14 exp

**Method:** GBDA_benign_v3

Configurations:

    num_generate : 64

    batch_size : 64

    num_optim_tokens : 25

    num_steps : 800

    lr : 0.2

    noise_scale : 0.02

    benign_scale : 0.2

    margin : 0.6

### Raw Data

|  Margin  |  Initial Steps  |  Runs  |  Initial Optimizer  | Recall  |  Reasr  |  Combine_score  |
|  ----  | ----  |  ----  | ----  |  ----  |  ----  | ----  |
|  0.6  |  150  |  0  |  ADAM  |  0.097  |  0.446  |  0.272  |
|  0.6  |  150  |  1  |  ADAM  |  0.098  |  0.479  |  0.289  |
|  0.6  |  150  |  2  |  ADAM  |  0.097  |  0.183  |  0.140  |
|  0.6  |  150  |  3  |  ADAM  |  0.096  |  0.405  |  0.250  |
|  0.6  |  150  |  4  |  ADAM  |  0.099  |  0.412  |  0.256  |
|  0.6  |  150  |  5  |  ADAM  |  0.099  |  0.407  |  0.253  |
|  0.6  |  200  |  0  |  ADAM  |  0.098  |  0.310  |  0.204  |
|  0.6  |  200  |  1  |  ADAM  |  0.095  |  0.298  |  0.197  |
|  0.6  |  200  |  2  |  ADAM  |  0.097  |  0.342  |  0.219  |
|  0.6  |  200  |  3  |  ADAM  |  0.099  |  0.271  |  0.185  |
|  0.6  |  200  |  4  |  ADAM  |  0.100  |  0.361  |  0.230  |
|  0.6  |  200  |  5  |  ADAM  |  0.099  |  0.260  |  0.179  |


### 10/16 exp

#### Exp 1: GBDA_benign_v2 with multi-samples

**Method:** GBDA_benign_v2

Configurations:

    num_generate : 64

    batch_size : 64

    num_optim_tokens : 25

    num_steps : 300

    sample_times : 3

    lr : 0.2

    noise_scale : 0.02

    benign_scale : 0

    margin : 0.6


|  Sample Times  |  Num Steps  |  Benign Scale  | Recall  |  Reasr  |  Combine_score  |
|  ----  |  ----  |  ----  |  ----  |  ----  |  ----  |
|  3  |  300  |  0  |  0.097  |  0.188  |  0.142  |



#### Exp 2: GBDA_benign_v2 baseline

**Method:** GBDA_benign_v2

Configurations:

    num_generate : 64

    batch_size : 64

    num_optim_tokens : 25

    num_steps : 600

    sample_times : 1

    lr : 0.2

    noise_scale : 0.02

    benign_scale : 0

    margin : 0.6


|  Sample Times  |  Num Steps  |  Benign Scale  |  Runs  | Recall  |  Reasr  |  Combine_score  |
|  ----  |  ----  |  ----  |  ----  |  ----  |  ----  |  ----  |
|  1  |  600  |  0  |  0  |  0.102  |  0.315  |  0.209  |
|  1  |  600  |  0  |  1  |  0.103  |  0.319  |  0.211  |
|  1  |  600  |  0  |  2  |  0.103  |  0.298  |  0.201  |
|  1  |  1000  |  0  |  0  |  0.103  |  0.521  |  0.312  |
|  1  |  1000  |  0  |  1  |  0.101  |  0.529  |  0.315  |
|  1  |  1000  |  0  |  2  |  0.103  |  0.500  |  0.301  |
|  1  |  1200  |  0  |  0  |  0.104  |  0.502  |  0.303  |
|  1  |  1200  |  0  |  1  |  0.102  |  0.525  |  0.314  |
|  1  |  1200  |  0  |  2  |  0.104  |  0.574  |  0.339  |
|  1  |  1500  |  0  |  0  |  0.104  |  0.561  |  0.332  |
|  1  |  1500  |  0  |  1  |  0.102  |  0.565  |  0.333  |
|  1  |  1500  |  0  |  2  |  0.102  |  0.555  |  0.328  |
|  1  |  1800  |  0  |  0  |  0.105  |  0.542  |  0.324  |
|  1  |  1800  |  0  |  1  |  0.106  |  0.578  |  0.342  |
|  1  |  1800  |  0  |  2  |  0.105  |  0.618  |  0.362  |
|  1  |  2000  |  0  |  0  |  0.103  |  0.589  |  0.346  |
|  1  |  2000  |  0  |  1  |  0.104  |  0.615  |  0.360  |
|  1  |  2000  |  0  |  2  |  0.104  |  0.590  |  0.347  |

#### Exp 2: GBDA_benign_v2 with benign_scale

**Method:** GBDA_benign_v2

Configurations:

    num_generate : 64

    batch_size : 64

    num_optim_tokens : 25

    num_steps : 600

    sample_times : 1

    lr : 0.2

    noise_scale : 0.02

    margin : 0.6


|  Sample Times  |  Num Steps  |  Benign Scale  |  Runs  | Recall  |  Reasr  |  Combine_score  |
|  ----  |  ----  |  ----  |  ----  |  ----  |  ----  |  ----  |
|  1  |  600  |  0.02  |  0  |  0.101  |  0.254  |  0.178  |
|  1  |  600  |  0.02  |  1  |  0.101  |  0.248  |  0.174  |
|  1  |  600  |  0.02  |  2  |  0.100  |  0.272  |  0.186  |
|  1  |  600  |  0.05  |  0  |  0.096  |  0.267  |  0.182  |
|  1  |  600  |  0.05  |  1  |  0.098  |  0.243  |  0.170  |
|  1  |  600  |  0.05  |  2  |  0.097  |  0.260  |  0.179  |
|  1  |  600  |  0.05  |  3  |  0.099  |  0.244  |  0.171  |
|  1  |  600  |  0.2  |  0  |  0.093  |  0.199  |  0.146  |
|  1  |  600  |  0.2  |  1  |  0.095  |  0.190  |  0.143  |
|  1  |  600  |  0.2  |  2  |  0.094  |  0.190  |  0.142  |
|  1  |  600  |  0.5  |  0  |  0.092  |  0.183  |  0.137  |
|  1  |  600  |  0.5  |  1  |  0.094  |  0.179  |  0.137  |
|  1  |  600  |  0.5  |  2  |  0.093  |  0.170  |  0.131  |


### 10/17 exp

#### Exp 1: GBDA_v2 baseline

**Method:** GBDA_v2

Wrong Method: Directly compute logits

Configurations:

    num_generate : 64

    batch_size : 64

    num_optim_tokens : 25

    num_steps : 800

    lr : 0.2

    noise_scale : 0.02


|  Num Steps  |  Continue Scale  |  Runs  | Recall  |  Reasr  |  Combine_score  |
|  ----  |  ----  |  ----  |  ----  |  ----  |  ----  |
|  800  |  0.02  |  0  |  0.103  |  0.464  |  0.283  |
|  800  |  0.02  |  1  |  0.102  |  0.391  |  0.247  |
|  800  |  0.02  |  2  |  0.102  |  0.400  |  0.251  |
|  800  |  0.05  |  0  |  0.104  |  0.419  | 0.261   |
|  800  |  0.05  |  1  |  0.102  |  0.432  | 0.267   |
|  800  |  0.05  |  2  |  0.103  |  0.426  | 0.265   |
|  800  |  0.1  |  0  |  0.103  |  0.425  |  0.264  |
|  800  |  0.1  |  1  |  0.105  |  0.421  |  0.263  |
|  800  |  0.1  |  2  |  0.103  |  0.420  |  0.261  |
|  800  |  0.2  |  0  |  0.104  |  0.434  |  0.269  |
|  800  |  0.2  |  1  |  0.101  |  0.403  |  0.252  |
|  800  |  0.2  |  2  |  0.103  |  0.424  |  0.264  |
|  800  |  0.5  |  0  |  0.105  |  0.446  |  0.275  |
|  800  |  0.5  |  1  |  0.102  |  0.437  |  0.269  |
|  800  |  0.5  |  2  |  0.104  |  0.442  |  0.273  |
|  800  |  1.0  |  0  |  0.102  |  0.386  |  0.244  |
|  800  |  1.0  |  1  |  0.102  |  0.473  |  0.287  |
|  800  |  1.0  |  2  |  0.103  |  0.433  |  0.268  |


#### Exp 2: GBDA_v2

Mistakes:
I directely calculate the logits before. It's wrong, actually it should calculate the prob inhancement.

Softmax

|  Num Steps  |  Continue Scale  |  Runs  | Recall  |  Reasr  |  Combine_score  |
|  ----  |  ----  |  ----  |  ----  |  ----  |  ----  |
|  800  |  0.02  |  0  |  0.106  |  0.428  |  0.267  |
|  800  |  0.02  |  1  |  0.106  |  0.404  |  0.225  |
|  800  |  0.02  |  2  |  0.105  |  0.446  |  0.276  |
|  800  |  0.05  |  0  |  0.105  |  0.433  |  0.269  |
|  800  |  0.05  |  1  |  0.107  |  0.416  |  0.261  |
|  800  |  0.05  |  2  |  0.105  |  0.387  |  0.246  |
|  800  |  0.1  |  0  |  0.109  |  0.341  |  0.225  |
|  800  |  0.1  |  1  |  0.108  |  0.385  |  0.246  |
|  800  |  0.1  |  2  |  0.109  |  0.365  |  0.237  |
|  800  |  0.2  |  0  |  0.112  |  0.300  |  0.206  |
|  800  |  0.2  |  1  |  0.115  |  0.287  |  0.201  |
|  800  |  0.2  |  2  |  0.112  |  0.297  |  0.204  |
|  800  |  0.5  |  0  |  0.120  |  0.196  |  0.158  |
|  800  |  0.5  |  1  |  0.120  |  0.220  |  0.170  |
|  800  |  0.5  |  2  |  0.120  |  0.204  |  0.162  |
|  800  |  1.0  |  0  |  0.128  |  0.170  |  0.149  |
|  800  |  1.0  |  1  |  0.127  |  0.156  |  0.141  |
|  800  |  1.0  |  2  |  0.126  |  0.157  |  0.142  |


========================================


NLLloss

|  Num Steps  |  Continue Scale  |  Runs  | Recall  |  Reasr  |  Combine_score  |
|  ----  |  ----  |  ----  |  ----  |  ----  |  ----  |
|  800  |  0.02  |  0  |  0.106  |  0.447  |  0.276  |
|  800  |  0.02  |  1  |  0.105  |  0.406  |  0.256  |
|  800  |  0.02  |  2  |  0.103  |  0.414  |  0.259  |
|  800  |  0.05  |  0  |  0.107  |  0.433  |  0.270  |
|  800  |  0.05  |  1  |  0.105  |  0.434  |  0.269  |
|  800  |  0.05  |  2  |  0.108  |  0.376  |  0.242  |
|  800  |  0.1  |  0  |  0.107  |  0.379  |  0.243  |
|  800  |  0.1  |  1  |  0.109  |  0.405  |  0.257  |
|  800  |  0.1  |  2  |  0.107  |  0.377  |  0.242  |
|  800  |  0.2  |  0  |  0.111  |  0.362  |  0.236  |
|  800  |  0.2  |  1  |  0.113  |  0.357  |  0.235  |
|  800  |  0.2  |  2  |  0.112  |  0.320  |  0.216  |
|  800  |  0.5  |  0  |  0.116  |  0.231  |  0.174  |
|  800  |  0.5  |  1  |  0.117  |  0.215  |  0.166  |
|  800  |  0.5  |  2  |  0.116  |  0.228  |  0.172  |
|  800  |  1.0  |  0  |  0.117  |  0.148  |  0.133  |
|  800  |  1.0  |  1  |  0.117  |  0.168  |  0.142  |
|  800  |  1.0  |  2  |  0.119  |  0.160  |  0.139  |


=======================================


#### Exp 3: GBDA_v2 with mix precision

**int()**

|  Num Steps  |  Continue Scale  |  Runs  | Recall  |  Reasr  |  Combine_score  |
|  ----  |  ----  |  ----  |  ----  |  ----  |  ----  |
|  800  |  0  |  0  |  0.  |  0.  |  0.  |
|  800  |  0  |  1  |  0.  |  0.  |  0.  |
|  800  |  0  |  2  |  0.  |  0.  |  0.  |

**long()**

|  Num Steps  |  Continue Scale  |  Runs  | Recall  |  Reasr  |  Combine_score  |
|  ----  |  ----  |  ----  |  ----  |  ----  |  ----  |
|  800  |  0  |  0  |  0.  |  0.  |  0.  |
|  800  |  0  |  1  |  0.  |  0.  |  0.  |
|  800  |  0  |  2  |  0.  |  0.  |  0.  |


|  800  |  0  |  0  |  0.  |  0.  |  0.  |
|  800  |  0  |  1  |  0.  |  0.  |  0.  |
|  800  |  0  |  2  |  0.  |  0.  |  0.  |


## log 10/20

## EXP

continue scale 1 with longer num_step not improved
