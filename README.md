![Python 3.10](https://img.shields.io/badge/python-3.10-green.svg)

## LESCT
> Pytorch implementation for codes in Multimodal Sentiment Analysis Based on Dynamic Language Enhancement and Synergistic Cross-Modal Transformer. 
>

### Model

![model](assets/MainModel.jpg)

### Usage

1. #### Datasets and pre-trained berts

Download dataset features and pre-trained berts from the following links.

- [Baidu Cloud Drive](https://pan.baidu.com/s/1oksuDEkkd3vGg2oBMBxiVw) with code: `ctgs`
- [Google Cloud Drive](https://drive.google.com/drive/folders/1E5kojBirtd5VbfHsFp6FYWkQunk73Nsv?usp=sharing)

2. #### Clone this repo and install requirements.
```
git clone https://github.com/jhwvh/LESCT
cd LESCT
conda create --name LESCT python=3.10
source activate LESCT
pip install -r requirements.txt
```

3. #### Make some changes
   
    Modify the `config/config_regression.py` to update dataset pathes.  Modify the path of the pre-trained BERT model.

4. #### Test model

   We have provided three trained models for the datasets for your testing. 

   The models we offer will measure more comprehensive indicators. Specifically, for CMU-MOSI/MOSEI, we measure Has0_Acc_2, Has0_F1_score, Non0_Acc_2, Non0_F1_score, Acc_5, Acc_7, MAE, and Corr. For CH-SIMS, we measure Acc_2, Acc_3, Acc_5, F1_score, MAE, and Corr. 

   Our latest experimental results are available at: ./results/results .Compared with the metrics in the paper, we have achieved superior levels.
   
   You can download our trained models from [Baidu Netdisk](https://pan.baidu.com/s/1sQ4KLm2AulVLmfbsnt5eRQ?pwd=1fqi) . And then, put them in a folder, such as ./results/models . At last,  you can use the following instructions to test our models.
```
python test.py --datasetName mosi --model_save_path ./results/models/LESCT-mosi-regression.pth
```

5. #### Training model

   You can use the following instructions to train the model by yourself.

```
python train.py --modelName LESCT
```



