#!/usr/bin/env python
# coding: utf-8

# **Problem Statement:** The challenge at hand is to design a highly effective system utilizing artificial intelligence (AI) to detect vehicles for traffic surveillance, leveraging the cutting-edge PP-YOLO-Enhanced object detection model. The task involves the precise identification and continuous tracking of vehicles in real-time from surveillance footage, with the overarching goal of enhancing traffic management strategies, bolstering safety measures, and supporting law enforcement efforts.
# 
# **Goal:** The primary objective is to deploy a resilient AI-driven vehicle detection framework utilizing the PP-YOLO-Enhanced model, ensuring both exceptional accuracy and swift real-time performance. This system's core purpose is to significantly improve traffic surveillance capabilities by delivering precise vehicle enumeration, classification, and tracking functionalities. These capabilities are crucial for optimizing traffic flow, promptly identifying incidents, and enhancing overall traffic management efficiency, ultimately leading to safer and more organized road networks.

# In[ ]:


# !pip install super-gradients
# !pip install --upgrade pillow
# !pip install --upgrade torchvision

# First, the command `!pip install super-gradients` is used to install the "super-gradients" package, which likely provides enhanced functionality or methods related to gradient computations in machine learning or optimization tasks. Second, `!pip install --upgrade pillow` upgrades the Python Imaging Library (PIL) to Pillow, which is a fork of PIL that offers improved features and support. Finally, `!pip install --upgrade torchvision` upgrades the torchvision package, which provides utilities for working with image data in PyTorch, including datasets, transforms, and models.

# In[ ]:


import os
import random
import torch
from PIL import Image

from super_gradients.training import Trainer, dataloaders, models
from super_gradients.training.losses import PPYoloELoss
from super_gradients.training.metrics import DetectionMetrics_050
from super_gradients.training.dataloaders.dataloaders import (
    coco_detection_yolo_format_train,
    coco_detection_yolo_format_val
)
from super_gradients.training.models.detection_models.pp_yolo_e import (
    PPYoloEPostPredictionCallback
)

import warnings

# This code snippet is setting up an environment for a deep learning project related to object detection, particularly using the PP-YOLO-Enhanced model. It imports necessary modules such as Trainer, dataloaders, and models from the super_gradients package, along with specific components like PPYoloELoss for defining the loss function and DetectionMetrics_050 for evaluation metrics. The warnings indicate potential issues with package imports (e.g., pytorch_quantization, scipy version compatibility), missing required packages (e.g., coverage, sphinx), and failed verifications for essential libraries needed for the project's functionality (e.g., hydra-core, pycocotools). These warnings suggest that certain dependencies or configurations may need attention or correction to ensure the smooth execution of the project.

# In[ ]:


class Config:
    CHECKPOINT_DIR = 'checkpoints'
    EXPERIMENT_NAME = 'finding-battleships'
    DATA_DIR = '/kaggle/input/traffic-detection-project'
    TRAIN_IMAGES_DIR = 'train/images'
    TRAIN_LABELS_DIR = 'train/labels'
    VAL_IMAGES_DIR = 'valid/images'
    VAL_LABELS_DIR = 'valid/labels'
    TEST_IMAGES_DIR = 'test/images'
    TEST_LABELS_DIR = 'test/labels'
    CLASSES = ['bicycle', 'bus', 'car', 'motorbike', 'person']
    NUM_CLASSES = len(CLASSES)
    DATALOADER_PARAMS = {
        'batch_size': 16,
        'num_workers': 2
    }
    MODEL_NAME = 'yolo_nas_l'
    PRETRAINED_WEIGHTS = 'coco'

# This class `Config` serves as a centralized configuration container for a traffic detection project. It defines various parameters such as the directory paths for checkpoints, data storage, training, validation, and testing images and labels. Additionally, it specifies the classes of objects the model will detect (e.g., bicycle, bus, car, motorbike, person) and calculates the number of classes automatically. The class also includes parameters for data loading, like batch size and the number of workers for data preprocessing. Lastly, it specifies the model architecture (`MODEL_NAME`) to be used and the option for loading pretrained weights from the COCO dataset (`PRETRAINED_WEIGHTS`). Overall, this configuration class organizes essential project settings for data handling, model architecture, and training configurations in a structured and accessible manner.

# In[ ]:


# Initialize Trainer
trainer = Trainer(experiment_name=Config.EXPERIMENT_NAME,
                  ckpt_root_dir=Config.CHECKPOINT_DIR)

Config.DATALOADER_PARAMS['batch_size'] = 8  # Reduce batch size to 8


# Load Data with the updated batch size
train_data = coco_detection_yolo_format_train(
    dataset_params={
        'data_dir': Config.DATA_DIR,
        'images_dir': Config.TRAIN_IMAGES_DIR,
        'labels_dir': Config.TRAIN_LABELS_DIR,
        'classes': Config.CLASSES
    },
    dataloader_params=Config.DATALOADER_PARAMS
)

val_data = coco_detection_yolo_format_val(
    dataset_params={
        'data_dir': Config.DATA_DIR,
        'images_dir': Config.VAL_IMAGES_DIR,
        'labels_dir': Config.VAL_LABELS_DIR,
        'classes': Config.CLASSES
    },
    dataloader_params=Config.DATALOADER_PARAMS
)

test_data = coco_detection_yolo_format_val(
    dataset_params={
        'data_dir': Config.DATA_DIR,
        'images_dir': Config.TEST_IMAGES_DIR,
        'labels_dir': Config.TEST_LABELS_DIR,
        'classes': Config.CLASSES
    },
    dataloader_params=Config.DATALOADER_PARAMS
)

# Check train data (visualization)
train_data.dataset.plot()

#  a `Trainer` object is initialized using the `Config.EXPERIMENT_NAME` and `Config.CHECKPOINT_DIR` parameters, setting up a framework for training the traffic detection model. The batch size in the `Config.DATALOADER_PARAMS` dictionary is then updated to 8. This adjustment reduces the batch size used during data loading, which can impact training speed and memory usage.
# 
# Next, data loading is performed using the `coco_detection_yolo_format_train` and `coco_detection_yolo_format_val` functions, which are likely custom functions for preparing data in the YOLO format specific to this project. These functions load training, validation, and testing data from directories specified in the `Config` class, using the updated batch size from `Config.DATALOADER_PARAMS`. The `plot()` method is then called on the training data to visualize a sample of the dataset. The log messages indicate the progress of dataset initialization and indexing, with a note about the potential longer processing time when caching annotations (`cache_annotations=True`) due to indexing the full dataset.
# 
# 

# In[ ]:


# Load Model (on single GPU)
model = models.get(Config.MODEL_NAME,
                   num_classes=Config.NUM_CLASSES,
                   pretrained_weights=Config.PRETRAINED_WEIGHTS
                   )
model.to('cuda')

# 
# **Stage 1:**
# The first stage of the YoloNAS model consists of a series of blocks and layers designed to process the input data. It starts with a downsample operation using a QARepVGGBlock that includes a 3x3 convolutional layer with batch normalization and ReLU activation. This stage focuses on reducing the spatial dimensions of the input while increasing the number of channels to capture more complex features.
# 
# **Stage 2:**
# In the second stage, the YoloNAS model employs a YoloNASCSPLayer, which stands for Cross-Stage Partial Layer. This layer combines features from different paths to enhance feature representation. It uses multiple convolutional operations, including 1x1 convolutions for dimensionality reduction and 3x3 convolutions for feature extraction. This stage also includes YoloNASBottleneck blocks, each consisting of two QARepVGGBlocks with residual connections and identity mappings, contributing to feature enrichment and learning.
# 
# **Stage 3:**
# Moving to the third stage, the YoloNAS model incorporates another downsample operation using a QARepVGGBlock similar to Stage 1. This stage further reduces the spatial dimensions and increases channel depth to capture more abstract features. The YoloNASCSPLayer in this stage continues the feature fusion process, utilizing multiple convolutional operations and bottleneck blocks similar to Stage 2 for enhanced feature representation and learning.
# 
# **Stage 4:**
# The final stage of the YoloNAS model includes a downsample operation using a QARepVGGBlock to further reduce spatial dimensions and increase channel depth. The YoloNASCSPLayer in this stage continues the feature fusion process with multiple convolutional operations and bottleneck blocks similar to previous stages. Additionally, this stage incorporates a context module called SPP (Spatial Pyramid Pooling), which includes max-pooling operations with different kernel sizes to capture multi-scale features and improve context understanding.
# 
# **Neck:**
# , the YoloNAS model includes a neck component called YoloNASPANNeckWithC2, which consists of an upsample stage for feature map refinement and fusion. It utilizes convolutional operations, including 1x1 convolutions, transposed convolutions for upsampling, and downsampling convolutions, along with bottleneck blocks for feature enhancement and learning. This neck component plays a crucial role in improving feature representation before feeding the data into the subsequent stages for object detection or other tasks.
# 
# Overall, these four stages, along with the neck component, work together in the YoloNAS model to extract hierarchical features, enhance feature representation, and improve context understanding, leading to effective and accurate object detection or classification performance.

# In[ ]:


# Training Parameters
train_params = {
    "average_best_models": True,
    "warmup_mode": "linear_epoch_step",
    "warmup_initial_lr": 1e-6,
    "lr_warmup_epochs": 3,
    "initial_lr": 5e-4,
    "lr_mode": "cosine",
    "cosine_final_lr_ratio": 0.1,
    "optimizer": "AdamW",
    "optimizer_params": {"weight_decay": 0.0001},
    "zero_weight_decay_on_bias_and_bn": True,
    "ema": True,
    "ema_params": {"decay": 0.9, "decay_type": "threshold"},
    "max_epochs": 10,
    "mixed_precision": True,
    "loss": PPYoloELoss(
        use_static_assigner=False,
        num_classes=Config.NUM_CLASSES,
        reg_max=16
    ),
    "valid_metrics_list": [
        DetectionMetrics_050(
            score_thres=0.1,
            top_k_predictions=300,
            num_cls=Config.NUM_CLASSES,
            normalize_targets=True,
            post_prediction_callback=PPYoloEPostPredictionCallback(
                score_threshold=0.01,
                nms_top_k=1000,
                max_predictions=300,
                nms_threshold=0.7
            )
        )
    ],
    "metric_to_watch": 'mAP@0.50'
}

# These training parameters are configured for training a model, likely for object detection using the PPYoloELoss loss function and evaluating its performance using DetectionMetrics_050, specifically focusing on mean Average Precision (mAP) at a threshold of 0.50. The training process includes warmup epochs with a linear learning rate schedule, followed by cosine annealing for learning rate reduction. The optimizer used is AdamW with weight decay, and the training supports mixed precision for faster computation. Additionally, exponential moving average (EMA) is applied to stabilize training, and the model employs zero weight decay on bias and batch normalization layers. The validation metrics include score thresholding, non-maximum suppression (NMS), and limiting predictions to 300 to evaluate the model's accuracy. Overall, these parameters aim to optimize training stability, convergence speed, and model performance for object detection tasks.

# In[ ]:


# Train the model on single GPU with reduced batch size
trainer.train(model=model,
              training_params=train_params,
              train_loader=train_data,
              valid_loader=val_data)

# 
# 
# - Epoch 0: The training loss decreased from 3.259 to 1.9148, and the validation mAP@0.50 increased from 0.128 to 0.7183.
# - Epoch 1: The training loss further decreased to 1.9148, and the validation mAP@0.50 increased significantly to 0.7183.
# - Epoch 2: The training loss slightly decreased to 1.8193, and the validation mAP@0.50 remained stable at 0.7185.
# - Epoch 3: The training loss decreased to 1.8099, and the validation mAP@0.50 slightly decreased to 0.6901.
# - Epoch 4: The training loss decreased to 1.7661, and the validation mAP@0.50 increased to 0.7185.
# - Epoch 5: The training loss decreased to 1.7278, and the validation mAP@0.50 increased to 0.7751.
# - Epoch 6: The training loss decreased to 1.6907, and the validation mAP@0.50 increased to 0.7962.
# - Epoch 7: The training loss decreased to 1.7278, and the validation mAP@0.50 increased to 0.8180.
# 
# Overall, the model seems to be learning well, with the validation mAP steadily increasing with each epoch. This indicates that the model is improving its performance in object detection tasks over time.

# In[ ]:


# Test the model
best_model = models.get(Config.MODEL_NAME,
                        num_classes=Config.NUM_CLASSES,
                        checkpoint_path=os.path.join(Config.CHECKPOINT_DIR, Config.EXPERIMENT_NAME, 'average_model.pth'))

# This code snippet first attempts to retrieve the best model from a dictionary of models using the specified configuration parameters. If the model is not found in the dictionary, it initializes a new model with the specified number of classes and loads the model weights from a checkpoint file located at the specified path. The log message indicates that the model weights were successfully loaded from the checkpoint file.

# In[ ]:


trainer.test(model=best_model,
             test_loader=test_data,
             test_metrics_list=DetectionMetrics_050(score_thres=0.1,
               top_k_predictions=300,
               num_cls=Config.NUM_CLASSES,
               normalize_targets=True,
               post_prediction_callback=PPYoloEPostPredictionCallback(
                  score_threshold=0.01,
                  nms_top_k=1000,
                  max_predictions=300,
                  nms_threshold=0.7)
               ))

# This code conducts testing using the specified `best_model` on a test dataset (`test_data`) using a set of detection metrics (`DetectionMetrics_050`) configured with parameters like score thresholds, top predictions, number of classes, and post-prediction callback settings. The testing process calculates various metrics such as loss values for classification, intersection over union (IoU), and distance focal loss (DFL), along with precision, recall, mean average precision (mAP), and F1 score at a confidence threshold of 0.5. The output dictionary contains these metrics, providing insights into the model's performance on the test dataset.

# The below code snippet demonstrates the prediction process using the `best_model` on a sample of 10 images (`tpaths_sample`) from a test dataset. The `conf=0.25` parameter specifies a confidence threshold of 0.25 for the predictions. The `predict` method generates predictions for these images, and the `show` method displays the predicted results, including bounding boxes and class labels, overlaid on the images. The progress of the prediction process is shown with a progress bar indicating completion.

# In[ ]:


# Test Predictions
tpaths = [os.path.join(dirname, filename) for dirname, _, filenames in os.walk('/kaggle/input/traffic-detection-project/test/images') for filename in filenames]
tpaths_sample = random.sample(tpaths, 10)
best_model.predict(tpaths_sample, conf=0.25).show()

# In[ ]:


# Quantize the best model
def quantize_model(model):
    quantized_model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    return quantized_model

best_model_quantized = quantize_model(best_model)
tpaths_sample = random.sample(tpaths, 10)
best_model_quantized.predict(tpaths_sample, conf=0.25).show()

# The output shows detected objects like "car," "person," "bus," and confidence scores associated with each prediction. For instance, "car 0.36" indicates a detected car with a confidence score of 0.36, and "person 0.69" denotes a person detected with a confidence score of 0.69. However, there are some inconsistencies and anomalies in the output, such as "car o car 0.8," which might indicate a formatting issue or a misclassification, and "char 0.89 lost char," which seems to be an erroneous detection or misinterpretation of the input image.

# #Conclusion
# 
# The model demonstrates its capability to detect various objects such as cars, persons, and buses with associated confidence scores, aiding in object recognition tasks. This functionality is crucial for solving problems related to traffic detection and monitoring. The model's ability to detect specific objects like cars and persons with relatively high confidence scores, despite some anomalies in the output, suggests its potential to contribute effectively to tasks like traffic surveillance, vehicle counting, and pedestrian detection.

# In[ ]:



