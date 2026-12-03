# Starlab 8년차
## Model Transformation

### ⚙️ Environment Setup
Docker should be installed prior to run this model.
1. Clone this repository
<pre><code>git clone https://github.com/wooriel/delta_processor_transfer.git</code></pre>
2. Pull docker image from [docker hub link](https://hub.docker.com/r/tensorflow/tensorflow/tags?name=1.3.0) and build docker file
<pre><code>docker pull tensorflow/tensorflow:1.3.0-gpu
docker build --build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g) -t delta_trans . </code></pre>
3. Create docker container
<pre><code>docker run --gpus all -it --name geo_trans_docker -v $(pwd):/home/user/delta_processor_transfer delta_trans</code></pre>
4. Compile PointNet++

Download PointNet++ from below git repository.
<pre><code>git clone https://github.com/charlesq34/pointnet2</code></pre>
Then compile the operators.
<pre><code>cd pointnet_plusplus/tf_ops/sampling
bash tf_sampling_compile.sh
ls -l tf_sampling_so.so

cd ../grouping
bash tf_grouping_compile.sh
ls -l tf_grouping_so.so

cd ../3d_interpolation
bash tf_interpolate_compile.sh
ls -l tf_interpolate_so.so

cd ../../..</code></pre>

5. If GPU is unavailable
Download Pointnet_plusplus for CPU from [link](https://drive.google.com/file/d/1cuHQMyQh95-LS13XGRphSPmXw0MJ-JCS/view?usp=drive_link)

### 📁 Data Download
The preprocessed ModelNet40 dataset can be downloaded from [link](https://drive.google.com/file/d/16DxyB5Wx_1xFfANvCX74Dp-OgQ1jVPlP/view?usp=drive_link)
The unzipped dataset should have below structure
<pre><code>ㄴdata_hdf5
  ㄴairplane_test.hdf5
  ㄴairplane_train.hdf5
  ㄴbed_test.hdf5
  ㄴbed_train.hdf5
  ㄴchair_test.hdf5
  ㄴchair_train.hdf5
  ㄴsofa_test.hdf5
  ㄴsofa_train.hdf5</code></pre>

### 🚆 Train
To train point cloud transfer model, run the command:
<pre><code>./train.py</code></pre>
This will train point cloud displacement between below form and category.
| Class | Domain 1 | Domain 2 |
|:-----:|:------:|:------:|
| airplane | skeleton | surface |
| airplane | skeleton | scan |
| airplane | scan | surface |
| chair | skeleton | surface |
| chair | skeleton | scan |
| chair | scan | surface |
| bed | cross-sectional profile | surface |
| sofa | cross-sectional profile | surface |
 

### 🧪 Test
The pretrained model can be downloaded from [link](https://drive.google.com/file/d/1shvGmgawGdOc-cbf3lkxmw1amLRQfbpr/view?usp=sharing)
The unzipped model should have below structure
<pre><code># Insert later</code></pre>
To test the pretrained model or trained model, run the command:
<pre><code>./test.py</code></pre>
To test without saving generated point cloud run the command:
<pre><code>./test_wo_save.py</code></pre>
