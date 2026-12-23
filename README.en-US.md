

# THUCNews-text-classification

### 1、Function Description

1. **Dataset Selection:** The `THUCNews` dataset is selected for training and testing in the Chinese text classification task.
2. **Data Preprocessing:** Preprocessing operations such as tokenization and vectorization are performed on the Chinese text to facilitate model understanding and processing.
3. **Model Selection:**
   - Initially, three neural models are preliminarily tried: `fastText`, `TextCNN`, and `LSTM`.
   - Subsequently, experiments are conducted using pre-trained models such as `BERT`, `RoBERTa`, and `ERNIE`.
   - Finally, a method combining `ERNIE` with a neural network is adopted to further improve accuracy.
4. **Model Training:** The selected models are trained using the training set. During training, the cross-entropy loss function and the Adam optimization algorithm are used to adjust model parameters to minimize loss.
5. **Model Evaluation:** The trained models are evaluated using the test set, including calculating accuracy and confusion matrices, to comprehensively assess model performance.

### 2、Dataset Selection

The THUCNews dataset is selected. It is a Chinese news text classification dataset provided by Tsinghua University, primarily used for Chinese text classification tasks. The dataset contains news texts from 14 different categories from Sina News.

The dataset categories include but are not limited to sports, entertainment, housing, education, politics, gaming, society, technology, stocks, and finance. Each category contains tens of thousands of news text samples, making it a relatively large Chinese text classification dataset.

In this experiment, 240,000 data samples are randomly sampled from the THUCNews dataset and split into training, validation, and test sets in a `10:1:1` ratio. Taking the training set as an example, it contains 200,000 samples covering ten categories, with each category evenly distributed (20,000 samples per category).

### 3、Model Design

- **Neural Network Models**

  1. **fastText**

     `fastText` is an open-source word vector computation and text classification tool released by Facebook in 2016. In terms of performance, it often rivals deep neural networks, yet trains orders of magnitude faster. The core idea of fastText is to sum/average the vectors of words and n-grams in a document to obtain a document vector, which is then used for softmax multi-class classification.

  2. **TextCNN** 

     `TextCNN` is a classic Convolutional Neural Network (CNN) architecture used for text classification and representation. It captures local text features through convolutional and pooling layers, extracting key information across the entire text. TextCNN uses multiple convolutional kernels to perform convolutions on the text, with each kernel responsible for capturing features of different sizes. These kernels slide over different window sizes in the text, where each window size corresponds to capturing a local pattern, such as a single word, phrase, or n-gram. After the convolutional layer, a pooling layer is typically used to downsample each convolutional feature map. A common pooling operation is Max Pooling, which extracts the maximum value for each channel in the feature map to preserve the most significant features. Pooling helps reduce feature dimensions while retaining the most important information.

  3. **RNN**

     `RNN` has inherent advantages in solving text classification problems. Through its recurrent structure processing sequence data, it can memorize previous information and use it for subsequent predictions or classifications. RNN processes input text step-by-step along the sequence. At each time step, it receives a word embedding vector and considers the previous hidden state to calculate the current hidden state. The last hidden state or the hidden states of the entire sequence are used for the text classification task. Typically, the last hidden state or the sequence representation is passed to a fully connected layer for classification.

- **Pre-trained Models**

  1. **BERT**

     `BERT` uses the Transformer architecture to consider context information from arbitrary positions in a text sequence simultaneously. Compared to traditional unidirectional language models (left-to-right or right-to-left), BERT predicts words or tokens bidirectionally, thereby better understanding context information. BERT learns language representations through large-scale unsupervised pre-training. In the pre-training phase, the model is trained on massive amounts of text data to learn general language representations. Subsequently, it can be applied to text classification via fine-tuning.

  2. **RoBERTa**

     `RoBERTa` further improves the model's generalization ability and performance over BERT through a series of optimizations, such as a stricter masking strategy, training on more data and longer sequences, and larger training batches. It achieves better results across various NLP tasks.

  3. **XLNet**

     `XLNet` is a natural language processing model proposed by Google. It combines the Transformer architecture with the concept of an autoregressive language model and utilizes pre-training and fine-tuning to solve NLP tasks. XLNet is trained autoregressively by considering all possible permutations of text fragments to maximize the likelihood of the pre-training data. This approach more comprehensively captures the correlations in text sequences compared to BERT's bidirectional masking and GPT's autoregressive training. By incorporating context words, XLNet leverages more information to predict the next token.

  4. **ERNIE**

     `ERNIE` is a language representation model proposed by Baidu. It combines language model pre-training with knowledge enhancement to better understand language and model linguistic expression. ERNIE adopts multi-task learning and knowledge fusion, improving the model's semantic understanding capabilities through various pre-training tasks and data sources. It often performs better in solving Chinese text classification tasks.

- **Improved Models Based on Pre-trained Models**

  1. **ERNIE-TextCNN**

     `ERNIE-TextCNN` fully leverages ERNIE's semantic understanding and knowledge fusion capabilities when processing text tasks, while simultaneously combining TextCNN's sensitivity to local features, comprehensively enhancing model performance.

  2. **ERNIE-RNN**

     `ERNIE` better understands semantics and extracts text features during the pre-training phase through multi-task learning and knowledge fusion. RNN effectively captures sequence information and long-term dependencies. `ERNIE-RNN` combines ERNIE's semantic understanding and knowledge fusion capabilities with RNN's sensitivity to sequence data, enabling modeling and understanding of text information at multiple levels.

  3. **ERNIE-RCNN**

     `ERNIE-RCNN` concatenates the information learned by ERNIE and RNN, allowing the model to fully utilize both ERNIE's semantic understanding and RNN's sequence processing capabilities. This approach preserves the dual information learned by ERNIE and RNN, enabling the model to understand and process text information more comprehensively. Compared to ERNIE-RNN (which discards ERNIE's learned content), ERNIE-RCNN's information fusion method is more holistic and is expected to perform better in some tasks.

### 4、Experimental Results Analysis

For this experiment, trained on a `3090`, the table below shows the model's best performance on the validation set and the time required for `one epoch`. An `early stop` strategy is adopted: when the accuracy on the validation set does not improve for 1,000 consecutive steps, training is stopped to prevent overfitting. The `epoch` size is set to `5`, and the RNN model type used in this experiment is Bi-LSTM.

<img src="https://zhenhanbai-1308312509.cos.ap-beijing.myqcloud.com/md_img/image-20231120212234569.png" alt="image-20231120212234569" style="zoom:50%;" />

<img src="https://zhenhanbai-1308312509.cos.ap-beijing.myqcloud.com/md_img/image-20231120212212385.png" alt="image-20231120212212385" style="zoom:50%;" />

| Model_Name    | Dev_Acc(%) | Time(s) |
| ------------- | ---------- | ------- |
| fastText      | 91.60      | **8**   | 
| TextCNN       | 94.21      | 22      |
| RNN           | 94.37      | 39      |
| BERT          | 95.86      | 381     |
| RoBERTa       | 95.92      | 105     |
| XLNet         | 95.99      | **470** |
| ERNIE         | 96.10      | 387     |
| ERNIE-TextCNN | 96.11      | 403     |
| ERNIE-RNN     | 96.07      | 398     |
| ERNIE-RCNN    | **96.32**  | 412     |

Analysis of the above results:

- **Accuracy:** The ERNIE-RCNN model achieved an accuracy of 96.32% on the validation set, outperforming other models. However, its training time is relatively long at 412 seconds. BERT and RoBERTa have very similar accuracy levels and complete training relatively quickly. Although fastText trains quickly, its accuracy is relatively lower. Overall, ERNIE-RCNN performs excellently in both accuracy and training efficiency.
- **Time/Speed:** fastText and the neural network models hold an advantage, especially fastText, which processes 200,000 data samples in 8 seconds while maintaining over 91% accuracy.

Overall, using pre-trained models and their combinations with subsequent neural networks can improve the accuracy for this task. However, this improvement comes with higher computational costs and longer training times. In practical applications, trade-offs and selections must be made based on specific requirements.

The test set was evaluated using the best-performing `ERNIE-RCNN` model, resulting in a Test Accuracy of `96.08%`. The table below provides the precision, recall, and F1-score for each class. The overall accuracy is 96.08%, and the accuracy, recall, and F1-score for each class are quite high, mostly ranging between 95% and 98%. This indicates that the model performs well across multiple classes and can effectively classify them into respective categories. The recall rate for some categories (such as "Politics") is slightly lower than others.

```python
              precision    recall  f1-score   support

          体育     0.9949    0.9840    0.9894      2000
          娱乐     0.9685    0.9840    0.9762      2000
          家居     0.9721    0.9590    0.9655      2000
          教育     0.9625    0.9630    0.9628      2000
          时政     0.9254    0.9430    0.9341      2000
          游戏     0.9784    0.9755    0.9770      2000
          社会     0.9514    0.9590    0.9552      2000
          科技     0.9696    0.9580    0.9638      2000
          股票     0.9465    0.9375    0.9420      2000
          财经     0.9403    0.9455    0.9429      2000

    accuracy                          0.9608      20000
   macro avg      0.9610    0.9608    0.9609      20000
weighted avg      0.9610    0.9608    0.9609      20000
```

```python
[[1968   14    1    2    9    1    4    0    0    1]
 [   2 1968    7    3    7    2    6    2    1    2]
 [   1   21 1918   13   11    6    7    9    6    8]
 [   0    5    1 1926   21    1   37    8    1    0]
 [   0    5    6   15 1886    2   19   17   40   10]
 [   1    7   11    5    1 1951    8    8    6    2]
 [   1    5    3   18   42    0 1918   11    0    2]
 [   1    0    5    8   27   28    9 1916    3    3]
 [   3    1    7    6   13    1    1    1 1875   92]
 [   1    6   14    5   21    2    7    4   49 1891]]
```

Analyzing the confusion matrix reveals some useful insights. For example, the "Society" category is misclassified as "Politics", and "Politics" is in turn misclassified as "Stocks". Additionally, the "Finance" category is frequently misclassified as "Stocks". Upon examining the misclassified test samples, it was found that some texts might contain multiple labels, leading to overlaps between certain content and different categories. To address this, increasing the training data could be beneficial, as it helps the model better understand the differences between categories, ultimately reducing such cross-classification occurrences.

```
data	label 	pre_label
分析称卫星相撞事件可能影响美太空政策及预算	时政	股票
台湾商人疑遭他人毒手在南非惨死家中	时政	社会
德国智库称德不需要美国式银行拯救计划	时政	股票
美科学家证实爱情可以维持永恒	时政	科技
我国重型巨型运载火箭研制列入发展规划(图)	时政	科技
连战次子连胜武周日完婚婚纱照提前曝光(组图)	时政	娱乐
扔鞋砸布什游戏风靡网络	时政	游戏
瑞典使用直升机营救濒危甲虫(图)	时政	科技
欧盟正式批准瑞士下月加入申根区	时政	股票
奥巴马反对只购买美国货条款	时政	股票
美能源部长朱棣文清华演讲杨振宁夫妇旁听	时政	教育
3名越南男子锯断旧炮弹时被炸死	时政	社会
台湾密宗大师林云过世弟子争遗产	时政	社会
英国1岁女童接受手术移植牛血管	时政	社会
```
