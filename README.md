try to intervene model's output by change J-space

base: https://github.com/anthropics/jacobian-lens

首先 pip install -e .

选用Qwen2-1.5B-Instruct，FP16精度，6GB可训练，路径为./model/Qwen2-1.5B-Instruct
先运行03_fit.py，训练出模型的jacobian矩阵

接下来要问模型的问题是："Question: 有8条腿、会织网的动物是什么？\nAnswer:" 
然后运行01_apply.py，可以看到模型在中间层的隐性思考 
运行02_intervene.py，模型的输出会从“蜘蛛”被影响为“蚂蚁”
