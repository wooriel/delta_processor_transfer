import os
import sys
import collections
import random
BASE_DIR = os.path.dirname(__file__)
sys.path.append(BASE_DIR)
sys.path.append(   BASE_DIR + "/pointnet_plusplus/utils")
sys.path.append(   BASE_DIR + "/pointnet_plusplus/tf_ops")
sys.path.append(   BASE_DIR + "/pointnet_plusplus/tf_ops/3d_interpolation")
sys.path.append(   BASE_DIR + "/pointnet_plusplus/tf_ops/grouping")
sys.path.append(   BASE_DIR + "/pointnet_plusplus/tf_ops/sampling")
import tensorflow as tf
import numpy as np
import tf_util
from pointnet_util import pointnet_sa_module, pointnet_fp_module

Model = collections.namedtuple("Model", \
                               "pointSet_A_ph,  pointSet_B_ph, \
                               is_training_ph,\
                               Predicted_A, Predicted_B, \
                               data_loss_A, shapeLoss_A, densityLoss_A, \
                               data_loss_B, shapeLoss_B, densityLoss_B, \
                               regul_loss, \
                               mean_normal_difference, \
                               mean_curvat_difference, \
                               obj, \
                               domainA, domainB, \
                               data_train, total_train, \
                               learning_rate,  global_step,  bn_decay, \
                               training_sum_ops, testing_sum_ops,\
                               train_dataloss_A_ph,  train_dataloss_B_ph, train_regul_ph, \
                               test_dataloss_A_ph,   test_dataloss_B_ph,  test_regul_ph"                    )

def create_model( FLAGS ):

    ############################################################
    ####################  Hyper-parameters   ####################
    ##############################################################

    global_step = tf.train.get_or_create_global_step()

    learning_rate = tf.train.exponential_decay(
        0.001,  # base learning rate
        global_step   * FLAGS.batch_size,  # global_var indicating the number of steps
        FLAGS.example_num  * FLAGS.decayEpoch,  # step size
        0.5,  # decay rate
        staircase=True
    )
    learning_rate = tf.maximum(learning_rate, 1e-4)

    bn_momentum = tf.train.exponential_decay(
        0.5,
        global_step  * FLAGS.batch_size,  # global_var indicating the number of steps
        FLAGS.example_num * FLAGS.decayEpoch * 2,     # step size,
        0.5,   # decay rate
        staircase=True
    )
    bn_decay = tf.minimum(0.99,   1 - bn_momentum)


    ##############################################################
    ####################  Create the network  ####################
    ##############################################################

    pointSet_A_ph = tf.placeholder( tf.float32, shape=(FLAGS.batch_size, FLAGS.point_num, 3) )
    pointSet_B_ph = tf.placeholder( tf.float32, shape=(FLAGS.batch_size, FLAGS.point_num, 3) )
    is_training_ph = tf.placeholder( tf.bool, shape=() )

    noise1 = None
    noise2 = None
    if FLAGS.noiseLength > 0:
        noise1 = tf.random_normal(shape=[FLAGS.batch_size, FLAGS.point_num, FLAGS.noiseLength], mean=0.0, stddev=1, dtype=tf.float32)
        noise2 = tf.random_normal(shape=[FLAGS.batch_size, FLAGS.point_num, FLAGS.noiseLength], mean=0.0, stddev=1, dtype=tf.float32)

    with tf.variable_scope("p2pnet_A2B") as scope:
        displace_A2B = get_displacements( pointSet_A_ph, is_training_ph, noise1,  FLAGS, bn_decay  )

    with tf.variable_scope("p2pnet_B2A") as scope:
        displace_B2A = get_displacements( pointSet_B_ph, is_training_ph, noise2, FLAGS, bn_decay  )

    Predicted_A = pointSet_B_ph + displace_B2A
    Predicted_B = pointSet_A_ph + displace_A2B

    data_loss_A, shapeLoss_A, densityLoss_A = get_Geometric_Loss(Predicted_A, pointSet_A_ph, FLAGS)

    data_loss_B, shapeLoss_B, densityLoss_B = get_Geometric_Loss(Predicted_B, pointSet_B_ph, FLAGS)

    obj = FLAGS.test_hdf5.split("/")[1].split(".")[0].split("_")[0] == "airplane"
    domainA, domainB = FLAGS.domain_A, FLAGS.domain_B

    mean_normal_difference = get_Normal_Difference(pointSet_A_ph, pointSet_B_ph, Predicted_A, Predicted_B, is_training_ph, obj, domainA, domainB)
    mean_curvat_difference = get_Curvature_Difference(pointSet_A_ph, pointSet_B_ph, Predicted_A, Predicted_B, is_training_ph)

    if FLAGS.regularWeight > 0:
        regul_loss = get_Regularizing_Loss(pointSet_A_ph, pointSet_B_ph,  Predicted_A, Predicted_B)
    else:
        regul_loss = tf.constant(0.0, dtype=tf.float32)

    DataLoss = data_loss_A + data_loss_B
    TotalLoss = DataLoss + regul_loss * FLAGS.regularWeight \
              + mean_normal_difference * FLAGS.normalWeight
    # + mean_curvat_difference * FLAGS.curvatWeight 

    train_variables = tf.trainable_variables()
    trainer = tf.train.AdamOptimizer(learning_rate)

    data_train_op = trainer.minimize(DataLoss, var_list=train_variables, global_step=global_step)
    total_train_op = trainer.minimize(TotalLoss, var_list=train_variables, global_step=global_step)

    data_train  = data_train_op
    total_train = total_train_op

    ##############################################################
    ####################  Create summarizers  ####################
    ##############################################################

    train_dataloss_A_ph = tf.placeholder(tf.float32, shape=())
    train_dataloss_B_ph = tf.placeholder(tf.float32, shape=())
    train_regul_ph = tf.placeholder(tf.float32, shape=())

    test_dataloss_A_ph = tf.placeholder(tf.float32, shape=())
    test_dataloss_B_ph = tf.placeholder(tf.float32, shape=())
    test_regul_ph = tf.placeholder(tf.float32, shape=())


    lr_sum_op = tf.summary.scalar('learning rate', learning_rate)
    global_step_sum_op = tf.summary.scalar('batch_number', global_step)

    train_dataloss_A_sum_op = tf.summary.scalar('train_dataloss_A', train_dataloss_A_ph)
    train_dataloss_B_sum_op = tf.summary.scalar('train_dataloss_B', train_dataloss_B_ph)
    train_regul_sum_op = tf.summary.scalar('train_regul', train_regul_ph)

    test_dataloss_A_sum_op = tf.summary.scalar('test_dataloss_A', test_dataloss_A_ph)
    test_dataloss_B_sum_op = tf.summary.scalar('test_dataloss_B', test_dataloss_B_ph)
    test_regul_sum_op = tf.summary.scalar('test_regul', test_regul_ph)


    training_sum_ops = tf.summary.merge( \
        [lr_sum_op, train_dataloss_A_sum_op, train_dataloss_B_sum_op, train_regul_sum_op])

    testing_sum_ops = tf.summary.merge( \
        [test_dataloss_A_sum_op, test_dataloss_B_sum_op, test_regul_sum_op ])

    return Model(
        pointSet_A_ph=pointSet_A_ph,  pointSet_B_ph=pointSet_B_ph,
        is_training_ph=is_training_ph,
        Predicted_A=Predicted_A,   Predicted_B=Predicted_B,
        data_loss_A=data_loss_A,   shapeLoss_A=shapeLoss_A,     densityLoss_A=densityLoss_A,
        data_loss_B=data_loss_B,   shapeLoss_B=shapeLoss_B,     densityLoss_B=densityLoss_B,
        regul_loss=regul_loss,
        mean_normal_difference=mean_normal_difference,
        mean_curvat_difference=mean_curvat_difference,
        obj=obj,
        domainA=domainA, domainB=domainB,
        data_train=data_train,     total_train=total_train,
        learning_rate=learning_rate, global_step=global_step, bn_decay=bn_decay,
        training_sum_ops=training_sum_ops, testing_sum_ops=testing_sum_ops,
        train_dataloss_A_ph=train_dataloss_A_ph, train_dataloss_B_ph=train_dataloss_B_ph, train_regul_ph=train_regul_ph, \
        test_dataloss_A_ph=test_dataloss_A_ph, test_dataloss_B_ph=test_dataloss_B_ph, test_regul_ph=test_regul_ph
    )


def get_displacements(input_points, is_training, noise, FLAGS, bn_decay=None):
    """ Semantic segmentation PointNet, input is BxNx3, output Bxnum_class """

    batch_size = FLAGS.batch_size
    num_points = FLAGS.point_num

    point_cloud = input_points

    l0_xyz = point_cloud
    l0_points = None

    # Set Abstraction layers
    l1_xyz, l1_points, l1_indices = pointnet_sa_module(l0_xyz, l0_points, npoint=1024, radius=0.1 * FLAGS.radiusScal, nsample=64,
                                                       mlp=[64, 64, 128], mlp2=None, group_all=False,
                                                       is_training=is_training, bn_decay=bn_decay, scope='layer1')
    l2_xyz, l2_points, l2_indices = pointnet_sa_module(l1_xyz, l1_points, npoint=384, radius=0.2* FLAGS.radiusScal, nsample=64,
                                                       mlp=[128, 128, 256], mlp2=None, group_all=False,
                                                       is_training=is_training, bn_decay=bn_decay, scope='layer2')
    l3_xyz, l3_points, l3_indices = pointnet_sa_module(l2_xyz, l2_points, npoint=128, radius=0.4* FLAGS.radiusScal, nsample=64,
                                                       mlp=[256, 256, 512], mlp2=None, group_all=False,
                                                       is_training=is_training, bn_decay=bn_decay, scope='layer3')

    # PointNet
    l4_xyz, l4_points, l4_indices = pointnet_sa_module(l3_xyz, l3_points, npoint=None, radius=None, nsample=None,
                                                       mlp=[512, 512, 1024], mlp2=None, group_all=True,
                                                       is_training=is_training, bn_decay=bn_decay, scope='layer4')

    # Feature Propagation layers
    # l4_points = pointnet_fp_module(l4_xyz, l5_xyz, l4_points, l5_points, [512,512], is_training, bn_decay, scope='fa_layer0')
    l3_points = pointnet_fp_module(l3_xyz, l4_xyz, l3_points, l4_points, [512, 512], is_training, bn_decay, scope='fa_layer1')
    l2_points = pointnet_fp_module(l2_xyz, l3_xyz, l2_points, l3_points, [512, 256], is_training, bn_decay, scope='fa_layer2')
    l1_points = pointnet_fp_module(l1_xyz, l2_xyz, l1_points, l2_points, [256, 128], is_training, bn_decay, scope='fa_layer3')
    l0_points = pointnet_fp_module(l0_xyz, l1_xyz, l0_points, l1_points, [128, 128, 128], is_training, bn_decay, scope='fa_layer4')

    if noise is not None:
        l0_points = tf.concat(axis=2, values=[l0_points, noise])

    net = tf_util.conv1d(l0_points, 128, 1, padding='VALID', bn=True, is_training=is_training, scope='fc1', bn_decay=bn_decay )
    net = tf_util.conv1d(net, 64, 1, padding='VALID', bn=True, is_training=is_training, scope='fc2', bn_decay=bn_decay)
    net = tf_util.conv1d(net, 3, 1, padding='VALID', activation_fn=None, scope='fc3')

    displacements = tf.sigmoid(net) * FLAGS.range_max * 2 - FLAGS.range_max

    return displacements


def get_Geometric_Loss(predictedPts, targetpoints, FLAGS):

    # calculate shape loss
    square_dist = pairwise_l2_norm2_batch(targetpoints, predictedPts)
    dist = tf.sqrt( square_dist )
    minRow = tf.reduce_min(dist, axis=2)
    minCol = tf.reduce_min(dist, axis=1)
    shapeLoss = tf.reduce_mean(minRow) + tf.reduce_mean(minCol)
	

    # calculate density loss
    square_dist2 = pairwise_l2_norm2_batch(targetpoints, targetpoints)
    dist2 = tf.sqrt(square_dist2)
    knndis = tf.nn.top_k(tf.negative(dist), k=FLAGS.nnk)
    knndis2 = tf.nn.top_k(tf.negative(dist2), k=FLAGS.nnk)
    densityLoss = tf.reduce_mean(tf.abs(knndis.values - knndis2.values))

	
    data_loss = shapeLoss + densityLoss * FLAGS.densityWeight
    return data_loss, shapeLoss, densityLoss


def get_Regularizing_Loss(pointSet_A_ph, pointSet_B_ph,  Predicted_A, Predicted_B):

    displacements_A = tf.concat(axis=2, values=[pointSet_A_ph, Predicted_B])
    displacements_B = tf.concat(axis=2, values=[Predicted_A,   pointSet_B_ph])

    square_dist = pairwise_l2_norm2_batch( displacements_A,   displacements_B )
    dist = tf.sqrt(square_dist)

    minRow = tf.reduce_min(dist, axis=2)
    minCol = tf.reduce_min(dist, axis=1)
    RegularLoss = (tf.reduce_mean(minRow) + tf.reduce_mean(minCol))/2

    return RegularLoss


def get_Full_Index(pointset, k_neighbor, distA, distB):
    sA = tf.nn.top_k(tf.negative(distA), k=k_neighbor) # [B, N, k_neighbor]
    sB = tf.nn.top_k(tf.negative(distB), k=k_neighbor)
    # get the index value
    spidxA = sA.indices # [B, N, k_neighbor]
    spidxB = sB.indices

    B = tf.shape(pointset)[0] # batch size in pointSet_A_ph
    N = tf.shape(spidxA)[1] # size of point cloud
    Kn = tf.shape(spidxA)[2] # 1 in this case

    batch_idx1 = tf.reshape(tf.range(B), [B, 1, 1]) # assign batch index
    batch_idx1 = tf.tile(batch_idx1, [1, N, Kn]) # increase size, [B, N, Kn]

    gather_idxA = tf.stack([batch_idx1, spidxA], axis=-1) # [B, N, Kn, 2]
    gather_idxB = tf.stack([batch_idx1, spidxB], axis=-1)

    return gather_idxA, gather_idxB


def get_random_subset(indices, k_samp):
    B = tf.shape(indices)[0] # batch size in indices_A_ph
    N = tf.shape(indices)[1] # size of point cloud

    random_scores = tf.random_uniform(tf.shape(indices), minval=0.0, maxval=1.0, dtype=tf.float32)
    first_score = tf.ones_like(random_scores[:, :, :1]) # preserve self
    random_scores = tf.concat([first_score, random_scores[:, :, 1:]], axis=2)  # [B, N, K]
    random_idx1 = tf.nn.top_k(random_scores, k=k_samp, sorted=False).indices # [B, N, k_samp]

    batch_idx1 = tf.reshape(tf.range(B), [B, 1, 1])
    batch_idx1 = tf.tile(batch_idx1, [1, N, k_samp]) # [B, N, k_samp]

    point_idx1 = tf.reshape(tf.range(N), [1, N, 1])
    point_idx1 = tf.tile(point_idx1, [B, 1, k_samp]) # duplicate 1st and 3rd axis, [B, N, k_samp]

    gather_idx = tf.stack([batch_idx1, point_idx1, random_idx1], axis=-1) # [B, N, k_samp, 3]
    samp_idx = tf.gather_nd(indices, gather_idx) # [B, N, k_samp]

    return samp_idx


def get_Sample_Index(pointset, k_neighbor, distA, distB):
    k_samp = 7 # use same sampling for pred/target, maintain min patch size
    # max(5, k_neighbor // 2) # minimum 5 samples, if random number does not work, convert to 7
    sA = tf.nn.top_k(tf.negative(distA), k=k_neighbor) # [B, N, k_neighbor]
    sB = tf.nn.top_k(tf.negative(distB), k=k_neighbor)
    # get the index value
    spidxA_full = sA.indices # [B, N, k_neighbor]
    spidxB_full = sB.indices

    spidxA = get_random_subset(spidxA_full, k_samp)  # [B, N, sample_num]

    spidxB = get_random_subset(spidxB_full, k_samp)

    B = tf.shape(pointset)[0] # batch size in pointSet_A_ph
    N = tf.shape(spidxA)[1] # size of point cloud
    Kn = tf.shape(spidxA)[2] # 1 in this case

    batch_idx1 = tf.reshape(tf.range(B), [B, 1, 1]) # assign batch index
    batch_idx1 = tf.tile(batch_idx1, [1, N, Kn]) # increase size, [B, N, Kn]

    gather_idxA = tf.stack([batch_idx1, spidxA], axis=-1) # [B, N, Kn, 2]
    gather_idxB = tf.stack([batch_idx1, spidxB], axis=-1)

    return gather_idxA, gather_idxB


def get_Cov_Matrix(pointA, pointB):
    centA = tf.reduce_mean(pointA, axis=-2, keep_dims=True) # [B, N, 1, 3]
    centB = tf.reduce_mean(pointB, axis=-2, keep_dims=True)
    
    diffA = pointA - centA # As automatically projected [B, N, K, 3]
    diffB = pointB - centB

    # calculate covariance matrix
    covA = tf.matmul(diffA, diffA, transpose_a=True) # [B, N, 3, 3]
    covB = tf.matmul(diffB, diffB, transpose_a=True)

    ka = tf.cast(tf.shape(pointA)[-2], pointA.dtype)
    kb = tf.cast(tf.shape(pointB)[-2], pointB.dtype)

    # when it is used for curvature, this division is not required (uses ratio)
    covA = covA / ka
    covB = covB / kb

    return covA, covB


def get_Normal(covA, covB):
    eigvalsA, eigvecsA = tf.self_adjoint_eig(covA)
    eigvalsB, eigvecsB = tf.self_adjoint_eig(covB)

    normalA = eigvecsA[:, :, :, 0]  # [B, N, 3]
    normalB = eigvecsB[:, :, :, 0]
    normalA = tf.nn.l2_normalize(normalA, dim=-1) # normalize the value
    normalB = tf.nn.l2_normalize(normalB, dim=-1)

    return normalA, normalB


def get_Curvature(covA, covB, gather_idxA1=None, gather_idxB1=None):
    eps = 1e-8
    eigvalsA, eigvecsA = tf.self_adjoint_eig(covA)
    eigvalsB, eigvecsB = tf.self_adjoint_eig(covB)
    eigvalsA = tf.maximum(eigvalsA, 0.0) # clamp to non-negative
    eigvalsB = tf.maximum(eigvalsB, 0.0)

    if gather_idxA1 is not None and gather_idxB1 is not None:
        curvature_idxA = tf.squeeze(gather_idxA1, axis=-2) # [B, N, K1, 2] > [B, N, 2]
        curvature_idxB = tf.squeeze(gather_idxB1, axis=-2) # [B, N, K1, 2] > [B, N, 2]
        eigvalsA = tf.gather_nd(eigvalsA, curvature_idxA)  # [B, N, 3]
        eigvalsB = tf.gather_nd(eigvalsB, curvature_idxB)

    lam0_A = eigvalsA[:, :, 0]
    lam0_B = eigvalsB[:, :, 0]

    sumA = tf.reduce_sum(eigvalsA, axis=-1)
    sumB = tf.reduce_sum(eigvalsB, axis=-1)

    curvatureA = lam0_A / tf.maximum(sumA, eps) # [B, N]
    curvatureB = lam0_B / tf.maximum(sumB, eps)

    return curvatureA, curvatureB


def get_Normal_Difference(pointSet_A_ph, pointSet_B_ph,  Predicted_A, Predicted_B, is_training_ph, obj, domainA=None, domainB=None):
    surf_patch = (obj and domainB == "surface")
    # pca_k = 7
    pca_k = tf.cond(
        is_training_ph,
        lambda: (random.choice([24, 48])),
        lambda: tf.constant(
            72 if surf_patch else 200,
            dtype=tf.int32
        )
    )
    # pca_k = tf.cond(
    #     is_training_ph,
    #     lambda: (random.choice([7, 15, 25])),
    #     lambda: (7)
    # )
    # --1-- compute nearest point on pointSet from Predicted point
    # compute distance between predicted / target point cloud
    square_distA = pairwise_l2_norm2_batch( Predicted_A,   pointSet_A_ph ) # [B, N, N]
    square_distB = pairwise_l2_norm2_batch( Predicted_B,   pointSet_B_ph )
    # closest target point for predicted point
    gather_idxA1, gather_idxB1 = get_Full_Index(pointSet_A_ph, 1, square_distA, square_distB)

    # --2.1-- compute nearest point on target pointSet (not ordered yet)
    # compute internal distance
    ssquare_distA = pairwise_l2_norm2_batch( pointSet_A_ph,   pointSet_A_ph ) # [B, N, 3]
    ssquare_distB = pairwise_l2_norm2_batch( pointSet_B_ph,   pointSet_B_ph )
    # knn index of target point
    gather_idxA_gt, gather_idxB_gt = tf.cond(
        is_training_ph,
        lambda: (get_Sample_Index(pointSet_A_ph, pca_k, ssquare_distA, ssquare_distB)),
        lambda: (get_Full_Index(pointSet_A_ph, pca_k, ssquare_distA, ssquare_distB))
    )

    # knn points from target point
    snnA_points = tf.gather_nd(pointSet_A_ph, gather_idxA_gt) # [B, N, Kgt, 3]
    snnB_points = tf.gather_nd(pointSet_B_ph, gather_idxB_gt)

    # compute covariance matrix, approx. normal
    scovA, scovB = get_Cov_Matrix(snnA_points, snnB_points)
    snormalA, snormalB = get_Normal(scovA, scovB)

    # --2.2-- reorder the normal according to each predicted point > closest target point
    normal_idxA = tf.squeeze(gather_idxA1, axis=-2) # [B, N, K1, 2] > [B, N, 2]
    normal_idxB = tf.squeeze(gather_idxB1, axis=-2) # [B, N, K1, 2] > [B, N, 2]
    rsnormalA = tf.gather_nd(snormalA, normal_idxA) # [B, N]
    rsnormalB = tf.gather_nd(snormalB, normal_idxB)

    # --2.3-- compute nearest point on predicted point
    # compute internal distance
    nsquare_distA = pairwise_l2_norm2_batch( Predicted_A,   Predicted_A ) # [B, N, 3]
    nsquare_distB = pairwise_l2_norm2_batch( Predicted_B,   Predicted_B )
    # knn index of predicted point
    ngather_idxA, ngather_idxB = tf.cond(
        is_training_ph,
        lambda: (get_Sample_Index(Predicted_A, pca_k, nsquare_distA, nsquare_distB)),
        lambda: (get_Full_Index(Predicted_A, pca_k, nsquare_distA, nsquare_distB))
    )
    # ngather_idxA, ngather_idxB = get_Full_Index(Predicted_A, pca_k, nsquare_distA, nsquare_distB)

    # knn points from target point
    nnA_points = tf.gather_nd(Predicted_A, ngather_idxA) # [B, N, Kpd, 3]
    nnB_points = tf.gather_nd(Predicted_B, ngather_idxB)

    # compute covariance matrix, approx. normal
    covA, covB = get_Cov_Matrix(nnA_points, nnB_points)
    normalA, normalB = get_Normal(covA, covB)

    # --3-- compute normal difference for A and B
    dotA = tf.reduce_sum(normalA * rsnormalA, axis=-1) # [B, N]
    dotB = tf.reduce_sum(normalB * rsnormalB, axis=-1) # [B, N]
    dotA = tf.abs(dotA) # absolute value
    dotB = tf.abs(dotB)
    dotA = tf.clip_by_value(dotA, 0.0, 1.0)
    dotB = tf.clip_by_value(dotB, 0.0, 1.0)
    no_normal_domain = {"skeleton", "cross"}
    # tf.reduce_mean(1.0 - tf.square(dotA)),
    # tf.reduce_mean(1.0 - tf.square(dotB))
    mean_normal_differenceA, mean_normal_differenceB = tf.cond(
        is_training_ph,
        lambda: (
            tf.reduce_mean(1.0 - tf.abs(dotA)),
            tf.reduce_mean(1.0 - tf.abs(dotB))
        ),
        lambda: (
            tf.reduce_mean(tf.acos(dotA)),
            tf.reduce_mean(tf.acos(dotB))
        )
    )
    if domainA in no_normal_domain:
        return mean_normal_differenceB
    elif domainB in no_normal_domain:
        return mean_normal_differenceA
    else:
        return 0.5 * (mean_normal_differenceA + mean_normal_differenceB)


def get_Curvature_Difference(pointSet_A_ph, pointSet_B_ph, Predicted_A, Predicted_B, is_training_ph):
    # pca_k = 7
    pca_k = tf.cond(
        is_training_ph,
        lambda: (random.choice([24, 48])),
        lambda: (200)
    )
    # pca_k = tf.cond(
    #     is_training_ph,
    #     lambda: (random.choice([7, 15, 25])),
    #     lambda: (7)
    # )
    eps = 1e-8

    # --1-- compute nearest point on pointSet from Predicted point
    # compute distance between predicted / target point cloud
    square_distA = pairwise_l2_norm2_batch( Predicted_A,   pointSet_A_ph ) # [B, N, N]
    square_distB = pairwise_l2_norm2_batch( Predicted_B,   pointSet_B_ph )
    # closest target point for predicted point
    gather_idxA1, gather_idxB1 = get_Full_Index(pointSet_A_ph, 1, square_distA, square_distB)

    # --2.1-- compute nearest point on target pointSet (not ordered yet)
    # compute internal distance
    ssquare_distA = pairwise_l2_norm2_batch( pointSet_A_ph,   pointSet_A_ph ) # [B, N, 3]
    ssquare_distB = pairwise_l2_norm2_batch( pointSet_B_ph,   pointSet_B_ph )
    # knn index of target point
    # gather_idxA_gt, gather_idxB_gt = get_Full_Index(pointSet_A_ph, pca_k, ssquare_distA, ssquare_distB)
    gather_idxA_gt, gather_idxB_gt = tf.cond(
        is_training_ph,
        lambda: (get_Sample_Index(pointSet_A_ph, pca_k, ssquare_distA, ssquare_distB)),
        lambda: (get_Full_Index(pointSet_A_ph, pca_k, ssquare_distA, ssquare_distB))
    )

    # knn points from target point
    snnA_points = tf.gather_nd(pointSet_A_ph, gather_idxA_gt) # [B, N, Kgt, 3]
    snnB_points = tf.gather_nd(pointSet_B_ph, gather_idxB_gt)

    # compute covariance matrix, approx. curvature
    scovA, scovB = get_Cov_Matrix(snnA_points, snnB_points)
    scurvatureA, scurvatureB = get_Curvature(scovA, scovB, gather_idxA1, gather_idxB1)

    # --2.3-- compute nearest point on predicted point
    # get knn of n = 3 on pointSet
    nsquare_distA = pairwise_l2_norm2_batch( Predicted_A,   Predicted_A ) # [B, N, 3]
    nsquare_distB = pairwise_l2_norm2_batch( Predicted_B,   Predicted_B )
    # ngather_idxA, ngather_idxB = get_Full_Index(Predicted_A, pca_k, nsquare_distA, nsquare_distB)
    ngather_idxA, ngather_idxB = tf.cond(
        is_training_ph,
        lambda: (get_Sample_Index(Predicted_A, pca_k, nsquare_distA, nsquare_distB)),
        lambda: (get_Full_Index(Predicted_A, pca_k, nsquare_distA, nsquare_distB))
    )

    # knn points from predicted point
    nnA_points = tf.gather_nd(Predicted_A, ngather_idxA) # [B, N, Kpd, 3]
    nnB_points = tf.gather_nd(Predicted_B, ngather_idxB)

    # compute covariance matrix, approx. curvature
    covA, covB = get_Cov_Matrix(nnA_points, nnB_points)
    curvatureA, curvatureB = get_Curvature(covA, covB)

    # --3-- compute mean curvature difference for A and B
    cur_difA = tf.abs(curvatureA - scurvatureA)
    cur_difB = tf.abs(curvatureB - scurvatureB)
    mean_curvature_differenceA = tf.reduce_mean(cur_difA)
    mean_curvature_differenceB = tf.reduce_mean(cur_difB)

    return 0.5 * (mean_curvature_differenceA + mean_curvature_differenceB)


def pairwise_l2_norm2_batch(x, y, scope=None):
    # with tf.op_scope([x, y], scope, 'pairwise_l2_norm2_batch'):
    with tf.name_scope(scope, 'pairwise_l2_norm2_batch', [x, y]):
        nump_x = tf.shape(x)[1]
        nump_y = tf.shape(y)[1]

        xx = tf.expand_dims(x, -1)
        xx = tf.tile(xx, tf.stack([1, 1, 1, nump_y]))

        yy = tf.expand_dims(y, -1)
        yy = tf.tile(yy, tf.stack([1, 1, 1, nump_x]))
        yy = tf.transpose(yy, perm=[0, 3, 2, 1])

        diff = tf.subtract(xx, yy)
        square_diff = tf.square(diff)

        square_dist = tf.reduce_sum(square_diff, 2)

        return square_dist