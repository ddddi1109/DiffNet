# DiffNet

## Computational Cost Comparison
A comparison of the computational costs of DiffNet and the baseline models is available in the [compute_cost_comparison folder](./compute_cost_comparison/).
## Cross-Domain Results on RAIGes (Our dataset)
The [Cross-Domain Results on RAIGes](./Cross-Domain%20Results%20on%20RAIGes/) contains the cross-domain evaluation results for the RAIGes dataset.

## Cross-Domain Results on Public Datasets
The [Cross-Domain Results on Public Datasets](./Cross-Domain%20Results%20on%20Public%20Datasets/) folder
contains the recognition accuracy results for 
DiffNet and the baseline methods across environments, positions, and users on the MCD [1] dataset.


## Per-Class Accuracy (%) by Type of Unseen Activity Interference
*Abbreviations for the four types of activity interference: front–back walking (FB), object lifting (LT), left–right walking (LR), and hand waving (Waving).*

### Training activity interference: FB

Training used samples with FB interference and all samples without activity interference.

<table>
  <thead>
    <tr><th align="center"></th><th align="center" colspan="6" scope="colgroup">gesture class</th></tr>
    <tr><th align="center" scope="col">unseen interference</th><th align="center" scope="col">push</th><th align="center" scope="col">double push</th><th align="center" scope="col">Right side</th><th align="center" scope="col">double Right side</th><th align="center" scope="col">left side</th><th align="center" scope="col">double Right side</th></tr>
  </thead>
  <tbody>
    <tr><th align="center" scope="row">LT</th><td align="center">87.90%</td><td align="center">86.93%</td><td align="center">79.73%</td><td align="center">82.67%</td><td align="center">81.55%</td><td align="center">93.60%</td></tr>
    <tr><th align="center" scope="row">LR</th><td align="center">97.59%</td><td align="center">96.79%</td><td align="center">98.40%</td><td align="center">96.79%</td><td align="center">97.33%</td><td align="center">97.59%</td></tr>
    <tr><th align="center" scope="row">Waving</th><td align="center">91.44%</td><td align="center">93.85%</td><td align="center">91.71%</td><td align="center">88.77%</td><td align="center">90.40%</td><td align="center">95.20%</td></tr>
  </tbody>
</table>

### Training activity interference: LT

Training used samples with LT interference and all samples without activity interference.

<table>
  <thead>
    <tr><th align="center"></th><th align="center" colspan="6" scope="colgroup">gesture class</th></tr>
    <tr><th align="center" scope="col">unseen interference</th><th align="center" scope="col">push</th><th align="center" scope="col">double push</th><th align="center" scope="col">Right side</th><th align="center" scope="col">double Right side</th><th align="center" scope="col">left side</th><th align="center" scope="col">double Right side</th></tr>
  </thead>
  <tbody>
    <tr><th align="center" scope="row">FB</th><td align="center">99.73%</td><td align="center">99.47%</td><td align="center">91.20%</td><td align="center">90.40%</td><td align="center">90.67%</td><td align="center">92.00%</td></tr>
    <tr><th align="center" scope="row">LR</th><td align="center">99.20%</td><td align="center">99.73%</td><td align="center">99.73%</td><td align="center">98.13%</td><td align="center">96.26%</td><td align="center">96.26%</td></tr>
    <tr><th align="center" scope="row">Waving</th><td align="center">98.40%</td><td align="center">99.47%</td><td align="center">98.93%</td><td align="center">97.86%</td><td align="center">96.80%</td><td align="center">98.67%</td></tr>
  </tbody>
</table>

### Training activity interference: LR

Training used samples with LR interference and all samples without activity interference.

<table>
  <thead>
    <tr><th align="center"></th><th align="center" colspan="6" scope="colgroup">gesture class</th></tr>
    <tr><th align="center" scope="col">unseen interference</th><th align="center" scope="col">push</th><th align="center" scope="col">double push</th><th align="center" scope="col">Right side</th><th align="center" scope="col">double Right side</th><th align="center" scope="col">left side</th><th align="center" scope="col">double Right side</th></tr>
  </thead>
  <tbody>
    <tr><th align="center" scope="row">FB</th><td align="center">98.13%</td><td align="center">98.40%</td><td align="center">84.80%</td><td align="center">88.53%</td><td align="center">96.27%</td><td align="center">93.33%</td></tr>
    <tr><th align="center" scope="row">LT</th><td align="center">88.17%</td><td align="center">80.53%</td><td align="center">81.87%</td><td align="center">76.00%</td><td align="center">94.92%</td><td align="center">95.73%</td></tr>
    <tr><th align="center" scope="row">Waving</th><td align="center">96.79%</td><td align="center">95.45%</td><td align="center">92.51%</td><td align="center">89.57%</td><td align="center">97.60%</td><td align="center">97.33%</td></tr>
  </tbody>
</table>

### Training activity interference: Waving

Training used samples with Waving interference and all samples without activity interference.

<table>
  <thead>
    <tr><th align="center"></th><th align="center" colspan="6" scope="colgroup">gesture class</th></tr>
    <tr><th align="center" scope="col">unseen interference</th><th align="center" scope="col">push</th><th align="center" scope="col">double push</th><th align="center" scope="col">Right side</th><th align="center" scope="col">double Right side</th><th align="center" scope="col">left side</th><th align="center" scope="col">double Right side</th></tr>
  </thead>
  <tbody>
    <tr><th align="center" scope="row">FB</th><td align="center">98.93%</td><td align="center">99.47%</td><td align="center">87.20%</td><td align="center">91.47%</td><td align="center">94.13%</td><td align="center">94.13%</td></tr>
    <tr><th align="center" scope="row">LT</th><td align="center">98.39%</td><td align="center">98.13%</td><td align="center">92.27%</td><td align="center">91.20%</td><td align="center">95.72%</td><td align="center">98.40%</td></tr>
    <tr><th align="center" scope="row">LR</th><td align="center">100.00%</td><td align="center">99.73%</td><td align="center">98.67%</td><td align="center">98.13%</td><td align="center">97.06%</td><td align="center">97.33%</td></tr>
  </tbody>
</table>


[1] Yadong Li, Dongheng Zhang, Jinbo Chen, Jinwei Wan, Dong Zhang, Yang Hu, Qibin Sun, and Yan Chen, “Towards domain-independent and real-time gesture recognition using mmwave signal,” *IEEE Transactions on Mobile Computing*, vol. 22, no. 12, pp. 7355–7369, 2022.

