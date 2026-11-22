import logging
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Conv2D,
    Conv2DTranspose,
    Dropout,
    GroupNormalization,
    LeakyReLU,
    ReLU,
)
from tqdm import tqdm

from . import utils
from .hicGAN import (
    CustomReshapeLayer,
    Pairwise2DEmbeddingLayer,
    SplitChromatinStreamsLayer,
    Symmetrize2DLayer,
    build_condition_encoder,
)

log = logging.getLogger(__name__)


class HiCCGAN:
    """
    Phase 1 Pix2Pix Conditional GAN (adapted from rna-cgan-clean) sharing the same
    1D->2D Chromatin Condition Encoder and U-Net depth/backbone as Phase 2 Diffusion.
    """

    def __init__(
        self,
        log_dir: str,
        number_factors: int,
        loss_weight_pixel: float = 100,
        loss_weight_adversarial: float = 1.0,
        loss_weight_discriminator: float = 0.5,
        loss_weight_tv: float = 1e-10,
        loss_type_pixel: str = "L1",
        foreground_loss_weight: float = 10.0,
        underpred_boost_factor: float = 1.5,
        dropout_rate: float = 0.0,
        decay_steps: int = None,
        lr_alpha: float = 0.05,
        input_size: int = 256,
        plot_frequency: int = 20,
        plot_type: str = "png",
        learning_rate_generator: float = 2e-5,
        learning_rate_discriminator: float = 1e-6,
        adam_beta_1: float = 0.5,
        pretrained_model_path: str = "",
        scope=None,
        mixed_precision: bool = False,
        restore_checkpoint: bool = False,
        use_embedding: bool = True,
        enforce_symmetry: bool = True,
        use_pair_features: bool = False,
        bg_l1_weight: float = 0.0,
        loss_mode: str = "current",
        raw_target_mode: bool = False,
    ):
        super().__init__()
        self.mixed_precision = mixed_precision
        self.use_embedding = bool(use_embedding)
        self.enforce_symmetry = bool(enforce_symmetry)
        self.bg_l1_weight = float(bg_l1_weight)
        self.loss_mode = str(loss_mode or "current")
        self.raw_target_mode = bool(raw_target_mode)

        self.OUTPUT_CHANNELS = 1
        self.INPUT_CHANNELS = 1
        self.EMBEDDING_CHANNELS = 16
        self.input_size = 256
        if input_size in [64, 128, 256, 512, 768, 1024]:
            self.input_size = input_size
        self.number_factors = int(number_factors)
        self.use_pair_features = bool(use_pair_features) and (self.number_factors > self.input_size)
        self.loss_weight_pixel = float(loss_weight_pixel)
        self.loss_weight_discriminator = float(loss_weight_discriminator)
        self.loss_weight_adversarial = float(loss_weight_adversarial)
        self.loss_weight_tv = float(loss_weight_tv)
        self.loss_type_pixel = str(loss_type_pixel)
        self.foreground_loss_weight = float(foreground_loss_weight)
        self.underpred_boost_factor = float(underpred_boost_factor)
        self.dropout_rate = float(dropout_rate)
        self.decay_steps = int(decay_steps) if (decay_steps is not None and int(decay_steps) > 0) else None
        self.lr_alpha = float(lr_alpha)

        init_msg = (
            f"[MODEL-INIT] HiCCGAN (Pix2Pix cGAN) configuration: input_size={self.input_size}, "
            f"number_factors={self.number_factors}, use_embedding={self.use_embedding} "
            f"({'1D -> Pairwise 2D + Distance cnn_embedding' if self.use_embedding else 'Direct 2D Input'}), "
            f"use_pair_features={self.use_pair_features}, enforce_symmetry={self.enforce_symmetry}, "
            f"loss_mode={self.loss_mode}, raw_target_mode={self.raw_target_mode}, "
            f"loss_type_pixel={self.loss_type_pixel}, foreground_loss_weight={self.foreground_loss_weight}, "
            f"underpred_boost_factor={self.underpred_boost_factor}, bg_l1_weight={self.bg_l1_weight}, "
            f"dropout_rate={self.dropout_rate}, decay_steps={self.decay_steps}, mixed_precision={self.mixed_precision}"
        )
        log.info(init_msg)
        print(init_msg)

        if self.decay_steps is not None:
            gen_lr = tf.keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=float(learning_rate_generator),
                decay_steps=self.decay_steps,
                alpha=self.lr_alpha,
            )
            disc_lr = tf.keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=float(learning_rate_discriminator),
                decay_steps=self.decay_steps,
                alpha=self.lr_alpha,
            )
        else:
            gen_lr = float(learning_rate_generator)
            disc_lr = float(learning_rate_discriminator)

        self.generator_optimizer = tf.keras.optimizers.Adam(
            learning_rate=gen_lr, beta_1=adam_beta_1, name="Adam_Generator"
        )
        self.discriminator_optimizer = tf.keras.optimizers.Adam(
            learning_rate=disc_lr, beta_1=adam_beta_1, name="Adam_Discriminator"
        )
        if self.mixed_precision:
            self.generator_optimizer = tf.keras.mixed_precision.LossScaleOptimizer(self.generator_optimizer)
            self.discriminator_optimizer = tf.keras.mixed_precision.LossScaleOptimizer(self.discriminator_optimizer)

        if self.use_embedding:
            self.condition_encoder = self.build_condition_encoder()
            self.generator_embedding = self.condition_encoder
            self.discriminator_embedding = self.build_condition_encoder()
        else:
            self.condition_encoder = None
            self.generator_embedding = None
            self.discriminator_embedding = None

        self.generator = self.Generator()
        self.discriminator = self.Discriminator()

        self.log_dir = log_dir
        self.checkpoint_dir = os.path.join(self.log_dir, "training_checkpoints")
        self.checkpoint_prefix = os.path.join(self.checkpoint_dir, "ckpt")
        self.checkpoint = tf.train.Checkpoint(
            generator_optimizer=self.generator_optimizer,
            discriminator_optimizer=self.discriminator_optimizer,
            generator=self.generator,
            discriminator=self.discriminator,
        )
        self.start_epoch = 0
        if restore_checkpoint:
            latest_checkpoint = tf.train.latest_checkpoint(self.checkpoint_dir)
            print(f"Current checkpoint directory: {self.checkpoint_dir}")
            if latest_checkpoint:
                print(f"Restoring from checkpoint: {latest_checkpoint}")
                self.checkpoint.restore(latest_checkpoint)
                basename = os.path.basename(latest_checkpoint)
                m = re.search(r"ckpt-(\d+)$", basename)
                if m:
                    ckpt_num = int(m.group(1))
                else:
                    try:
                        ckpt_num = int(basename.split("-")[-1])
                    except Exception:
                        ckpt_num = 0
                self.start_epoch = ckpt_num
                print(f"Resuming from checkpoint #{ckpt_num}.")
            else:
                print("No checkpoint found. Starting from scratch.")

        self.plot_type = plot_type
        if self.plot_type not in ["png", "pdf", "svg"]:
            self.plot_type = "png"
            print("plot type {:s} unsupported, changed to png".format(plot_type))
        self.progress_plot_name = os.path.join(self.log_dir, "lossOverEpochs.{:s}".format(self.plot_type))
        self.progress_plot_frequency = plot_frequency
        self.example_plot_frequency = 5

        self.__gen_train_loss_epochs = []
        self.__gen_train_pixel_loss_epochs = []
        self.__gen_train_adv_loss_epochs = []
        self.__gen_train_tv_loss_epochs = []
        self.__disc_train_loss_true_epochs = []
        self.__disc_train_loss_fake_epochs = []
        self.__gen_val_loss_epochs = []
        self.__gen_val_pixel_loss_epochs = []
        self.__gen_val_adv_loss_epochs = []
        self.__gen_val_tv_loss_epochs = []
        self.__disc_val_loss_epochs = []

        self.__gen_train_loss_batches = []
        self.__gen_train_pixel_loss_batches = []
        self.__gen_train_adv_loss_batches = []
        self.__gen_train_tv_loss_batches = []
        self.__disc_train_loss_true_batches = []
        self.__disc_train_loss_fake_batches = []
        self.__gen_val_loss_batches = []
        self.__gen_val_pixel_loss_batches = []
        self.__gen_val_adv_loss_batches = []
        self.__gen_val_tv_loss_batches = []
        self.__disc_val_loss_batches = []

        self.__epoch_counter = 0
        self.__batch_counter = 0

        self.scope = scope if scope is not None else tf.distribute.get_strategy()

    def build_condition_encoder(
        self,
        nr_filters_list=[128, 128, 64, 32],
        kernel_width_list=[5, 5, 5, 5],
        apply_dropout: bool = False,
    ):
        return build_condition_encoder(
            input_size=self.input_size,
            number_factors=self.number_factors,
            use_pair_features=self.use_pair_features,
            enforce_symmetry=self.enforce_symmetry,
            nr_filters_list=nr_filters_list,
            kernel_width_list=kernel_width_list,
            apply_dropout=apply_dropout,
            name="CNN-embedding",
        )

    def cnn_embedding(
        self,
        nr_filters_list=[128, 128, 64, 32],
        kernel_width_list=[5, 5, 5, 5],
        apply_dropout: bool = False,
    ):
        return self.build_condition_encoder(
            nr_filters_list=nr_filters_list,
            kernel_width_list=kernel_width_list,
            apply_dropout=apply_dropout,
        )

    @staticmethod
    def downsample(filters, size, apply_batchnorm=True):
        initializer = tf.random_normal_initializer(0.0, 0.02)
        result = tf.keras.Sequential()
        result.add(
            Conv2D(
                filters,
                size,
                strides=2,
                padding="same",
                kernel_initializer=initializer,
                use_bias=False,
            )
        )
        if apply_batchnorm:
            n_groups = min(32, max(1, filters // 8))
            result.add(GroupNormalization(groups=n_groups, axis=-1))
        result.add(LeakyReLU(alpha=0.2))
        return result

    @staticmethod
    def upsample(filters, size, apply_dropout=False, dropout_rate: float = 0.0):
        initializer = tf.random_normal_initializer(0.0, 0.02)
        result = tf.keras.Sequential()
        result.add(
            Conv2DTranspose(
                filters,
                size,
                strides=2,
                padding="same",
                kernel_initializer=initializer,
                use_bias=False,
            )
        )
        n_groups = min(32, max(1, filters // 8))
        result.add(GroupNormalization(groups=n_groups, axis=-1))
        if apply_dropout and dropout_rate > 0.0:
            result.add(Dropout(float(dropout_rate)))
        result.add(ReLU())
        return result

    def Generator(self):
        if self.use_embedding:
            inputs = tf.keras.layers.Input(shape=[3 * self.input_size, self.number_factors], name="factorData")
            x_emb = self.generator_embedding(inputs)
        else:
            inputs = tf.keras.layers.Input(
                shape=[self.input_size, self.input_size, self.INPUT_CHANNELS], name="factorData"
            )
            x_emb = inputs
        x = x_emb

        num_downsamples = int(np.round(np.log2(self.input_size)))
        down_filters = [min(64 * (2 ** i), 512) for i in range(num_downsamples)]
        down_stack = [
            HiCCGAN.downsample(f, 4, apply_batchnorm=(i != 0 and i != num_downsamples - 1))
            for i, f in enumerate(down_filters)
        ]

        up_filters = [min(64 * (2 ** i), 512) for i in reversed(range(num_downsamples - 1))]
        up_stack = [
            HiCCGAN.upsample(
                f,
                4,
                apply_dropout=(i < 3 and self.dropout_rate > 0.0),
                dropout_rate=self.dropout_rate,
            )
            for i, f in enumerate(up_filters)
        ]

        initializer = tf.random_normal_initializer(0.0, 0.02)

        skips = []
        for down in down_stack:
            x = down(x)
            skips.append(x)

        skips = reversed(skips[:-1])

        for up, skip in zip(up_stack, skips):
            x = up(x)
            x = tf.keras.layers.Concatenate()([x, skip])

        x = tf.keras.layers.Conv2DTranspose(
            32, 4, strides=2, padding="same", kernel_initializer=initializer, use_bias=False
        )(x)
        x = GroupNormalization(groups=8, axis=-1)(x)
        x = LeakyReLU(alpha=0.2)(x)
        x = tf.keras.layers.Concatenate()([x, x_emb])
        x = Conv2D(32, 3, strides=1, padding="same", kernel_initializer=initializer)(x)
        x = LeakyReLU(alpha=0.2)(x)
        x = Conv2D(self.OUTPUT_CHANNELS, 1, strides=1, padding="same", kernel_initializer=initializer)(x)

        if self.enforce_symmetry:
            x = Symmetrize2DLayer(name="gen_symmetrize")(x)
        if self.raw_target_mode:
            x = tf.keras.layers.ReLU()(x)
        else:
            x = tf.keras.layers.Activation("sigmoid")(x)

        return tf.keras.Model(inputs=inputs, outputs=x, name="Generator")

    def generator_loss(self, disc_generated_output, gen_output, target):
        disc_generated_output = tf.cast(disc_generated_output, tf.float32)
        gen_output = tf.cast(gen_output, tf.float32)
        target = tf.cast(target, tf.float32)
        advers_loss = tf.reduce_mean(
            tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.ones_like(disc_generated_output), logits=disc_generated_output
            )
        )
        if self.loss_type_pixel == "L1":
            per_pixel_err = tf.abs(target - gen_output)
        else:
            per_pixel_err = tf.square(target - gen_output)

        fg_mask = tf.cast(target > 1e-5, tf.float32)
        if self.foreground_loss_weight > 0.0:
            pixel_weights = 1.0 + float(self.foreground_loss_weight) * fg_mask * (
                1.0 + 2.0 * tf.clip_by_value(target, 0.0, 1.0)
            )
            underpred_boost = 1.0 + (self.underpred_boost_factor - 1.0) * fg_mask * tf.cast(
                gen_output < target, tf.float32
            )
            pixel_loss = tf.reduce_mean(pixel_weights * underpred_boost * per_pixel_err)
        else:
            pixel_loss = tf.reduce_mean(per_pixel_err)

        if self.bg_l1_weight > 0.0:
            zero_mask = 1.0 - fg_mask
            bg_l1_loss = tf.reduce_mean(zero_mask * tf.abs(gen_output))
            pixel_loss = pixel_loss + float(self.bg_l1_weight) * bg_l1_loss

        tv_loss = tf.reduce_mean(tf.image.total_variation(gen_output))
        total_gen_loss = (
            self.loss_weight_pixel * pixel_loss
            + self.loss_weight_adversarial * advers_loss
            + self.loss_weight_tv * tv_loss
        )
        return total_gen_loss, advers_loss, pixel_loss, tv_loss

    def Discriminator(self):
        initializer = tf.random_normal_initializer(0.0, 0.02)

        def _maybe_symmetrize(tensor):
            if not self.enforce_symmetry:
                return tensor
            return Symmetrize2DLayer()(tensor)

        if self.use_embedding:
            inp = tf.keras.layers.Input(shape=[3 * self.input_size, self.number_factors], name="input_image")
            d = self.discriminator_embedding(inp)
        else:
            inp = tf.keras.layers.Input(
                shape=[self.input_size, self.input_size, self.INPUT_CHANNELS], name="input_image"
            )
            d = inp

        tar = tf.keras.layers.Input(shape=[self.input_size, self.input_size, self.OUTPUT_CHANNELS], name="target_image")
        d = tf.keras.layers.Concatenate()([d, tar])
        if self.input_size > 64:
            d = HiCCGAN.downsample(64, 4, False)(d)
            d = _maybe_symmetrize(d)
            d = HiCCGAN.downsample(128, 4)(d)
            d = _maybe_symmetrize(d)
        else:
            d = HiCCGAN.downsample(256, 4)(d)
            d = _maybe_symmetrize(d)
        d = HiCCGAN.downsample(256, 4)(d)
        d = _maybe_symmetrize(d)
        d = Conv2D(512, 4, strides=1, padding="same", kernel_initializer=initializer)(d)
        d = _maybe_symmetrize(d)
        d = LeakyReLU(alpha=0.2)(d)
        d = Conv2D(1, 4, strides=1, padding="same", kernel_initializer=initializer)(d)
        d = _maybe_symmetrize(d)
        return tf.keras.Model(inputs=[inp, tar], outputs=d, name="Discriminator")

    def discriminator_loss(self, disc_real_output, disc_generated_output):
        disc_real_output = tf.cast(disc_real_output, tf.float32)
        disc_generated_output = tf.cast(disc_generated_output, tf.float32)
        real_loss = tf.reduce_mean(
            tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.ones_like(disc_real_output), logits=disc_real_output)
        )
        generated_loss = tf.reduce_mean(
            tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.zeros_like(disc_generated_output), logits=disc_generated_output
            )
        )
        total_disc_loss = self.loss_weight_discriminator * (real_loss + generated_loss)
        return total_disc_loss, real_loss, generated_loss

    @tf.function
    def distributed_train_step(self, input_data):
        input_image, target = input_data[0]["factorData"], input_data[1]["out_matrixData"]
        per_replica_losses = self.scope.run(self.train_step, args=(input_image, target,))
        return self.scope.reduce(tf.distribute.ReduceOp.MEAN, per_replica_losses, axis=None)

    @tf.function
    def train_step(self, input_image, target):
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            gen_output = self.generator(input_image, training=True)

            disc_real_output = self.discriminator([input_image, target], training=True)
            disc_generated_output = self.discriminator([input_image, gen_output], training=True)

            gen_total_loss, gen_adv_loss, gen_pixel_loss, gen_tv_loss = self.generator_loss(
                disc_generated_output, gen_output, target
            )
            disc_loss, disc_real_loss, disc_gen_loss = self.discriminator_loss(
                disc_real_output, disc_generated_output
            )

            if self.mixed_precision:
                if hasattr(self.generator_optimizer, "get_scaled_loss"):
                    scaled_gen_loss = self.generator_optimizer.get_scaled_loss(gen_total_loss)
                elif hasattr(self.generator_optimizer, "scale_loss"):
                    scaled_gen_loss = self.generator_optimizer.scale_loss(gen_total_loss)
                else:
                    scaled_gen_loss = gen_total_loss
                if hasattr(self.discriminator_optimizer, "get_scaled_loss"):
                    scaled_disc_loss = self.discriminator_optimizer.get_scaled_loss(disc_loss)
                elif hasattr(self.discriminator_optimizer, "scale_loss"):
                    scaled_disc_loss = self.discriminator_optimizer.scale_loss(disc_loss)
                else:
                    scaled_disc_loss = disc_loss

        if self.mixed_precision:
            s_gen = gen_tape.gradient(scaled_gen_loss, self.generator.trainable_variables)
            if hasattr(self.generator_optimizer, "get_unscaled_gradients"):
                generator_gradients = self.generator_optimizer.get_unscaled_gradients(s_gen)
            else:
                generator_gradients = s_gen
            s_disc = disc_tape.gradient(scaled_disc_loss, self.discriminator.trainable_variables)
            if hasattr(self.discriminator_optimizer, "get_unscaled_gradients"):
                discriminator_gradients = self.discriminator_optimizer.get_unscaled_gradients(s_disc)
            else:
                discriminator_gradients = s_disc
        else:
            generator_gradients = gen_tape.gradient(gen_total_loss, self.generator.trainable_variables)
            discriminator_gradients = disc_tape.gradient(disc_loss, self.discriminator.trainable_variables)

        self.generator_optimizer.apply_gradients(zip(generator_gradients, self.generator.trainable_variables))
        self.discriminator_optimizer.apply_gradients(
            zip(discriminator_gradients, self.discriminator.trainable_variables)
        )
        return (
            gen_total_loss,
            disc_loss,
            disc_real_loss,
            disc_gen_loss,
            gen_pixel_loss,
            gen_adv_loss,
            gen_tv_loss,
        )

    @tf.function
    def validationStep(self, input_image, target):
        gen_output = self.generator(input_image, training=False)

        disc_real_output = self.discriminator([input_image, target], training=False)
        disc_generated_output = self.discriminator([input_image, gen_output], training=False)

        gen_total_loss, gen_adv_loss, gen_pixel_loss, gen_tv_loss = self.generator_loss(
            disc_generated_output, gen_output, target
        )
        disc_loss, _, _ = self.discriminator_loss(disc_real_output, disc_generated_output)
        return gen_total_loss, disc_loss, gen_pixel_loss, gen_adv_loss, gen_tv_loss

    def generate_images(self, model, test_input, tar, epoch: int):
        from . import evaluation

        inp_tensor = test_input["factorData"] if isinstance(test_input, dict) else test_input
        prediction = model(inp_tensor, training=False)
        tar_img = tf.cast(tar["out_matrixData"][0], tf.float32)
        pred_img = tf.cast(prediction[0], tf.float32)

        tar_raw = np.squeeze(np.asarray(tar_img, dtype=np.float64))
        pred_raw = np.squeeze(np.asarray(pred_img, dtype=np.float64))
        pred_mse = float(np.mean(np.square(tar_raw - pred_raw)))
        if self.raw_target_mode:
            gt_disp = np.maximum(tar_raw, 0.0)
            pred_disp = np.maximum(pred_raw, 0.0)
        else:
            gt_disp = np.clip(tar_raw, 0.0, 1.0)
            pred_disp = np.clip(pred_raw, 0.0, 1.0)
        mae_val = float(np.mean(np.abs(pred_disp - gt_disp)))

        inp_sample = np.asarray(inp_tensor[0], dtype=np.float64)
        inp_title = "Girdi (Input)"
        inp_xlabel = "Genomik Bin (j)"
        inp_ylabel = "Genomik Bin (i)"
        if inp_sample.ndim == 3 and inp_sample.shape[-1] == 1:
            inp_sample = inp_sample[:, :, 0]
        if (
            inp_sample.ndim == 2
            and self.use_embedding
            and self.use_pair_features
            and inp_sample.shape[0] == 3 * self.input_size
            and inp_sample.shape[1] >= self.input_size
        ):
            inp_disp = inp_sample[self.input_size : 2 * self.input_size, -self.input_size :]
            inp_title = "Girdi (2D Pair Window)"
        elif (
            inp_sample.ndim == 2
            and self.use_embedding
            and inp_sample.shape[0] == 3 * self.input_size
        ):
            inp_disp = inp_sample[self.input_size : 2 * self.input_size, :]
            inp_title = f"Girdi (1D Features, {inp_sample.shape[1]} ch)"
            inp_xlabel = "Feature Kanalı"
        elif inp_sample.ndim == 2:
            inp_disp = inp_sample
            inp_title = "Girdi (Input 2D)"
        else:
            inp_disp = np.squeeze(inp_sample)
            if inp_disp.ndim > 2:
                inp_disp = np.mean(inp_disp, axis=-1)
            inp_xlabel = "Kanal / Bin"

        figname = os.path.join(self.log_dir, "testpred_epoch_{:05d}.png".format(epoch))
        evaluation.render_comparison_panels(
            gt_mat=gt_disp,
            pred_mat=pred_disp,
            out_path=figname,
            input_mat=inp_disp,
            input_title=inp_title,
            gt_title="Gerçek (Ground Truth) [norm]",
            pred_title=f"cGAN Tahmin [MSE={pred_mse:.5f}]",
            residual_title=f"Fark / Residual (Pred - GT) [MAE={mae_val:.4f}]",
            suptitle=f"Epoch {epoch:05d} — cGAN Örnek Girdi, Gerçek, Tahmin ve Fark Haritası",
            input_xlabel=inp_xlabel,
            input_ylabel=inp_ylabel,
            dpi=150,
        )

    def fit(
        self,
        train_ds,
        epochs,
        test_ds,
        steps_per_epoch: int,
        validation_steps: int = 0,
        early_stopping_patience: int = 10,
    ):
        """
        Monitors deterministic validation pixel reconstruction loss (`val_pixel_loss`)
        for EarlyStopping (`patience=early_stopping_patience`, `min_delta=1e-6`),
        saves `generator_best.keras` whenever `val_pixel_loss` improves, and
        restores the best generator weights at the end of training (`generator_final.keras`).
        """
        distributed_dataset = self.scope.experimental_distribute_dataset(train_ds)

        if self.start_epoch > 0 and self.start_epoch < epochs:
            print(f"Resuming training from epoch {self.start_epoch}.")
        elif self.start_epoch >= epochs:
            print(f"Checkpoint epoch {self.start_epoch} is greater than or equal to total epochs {epochs}.")
            return

        best_val_pixel_loss = float("inf")
        best_epoch = -1
        patience_counter = 0
        best_weights = None
        last_epoch = self.start_epoch

        def _save_loss_files(ep_idx):
            disc_train_tot_epochs = [
                float(self.loss_weight_discriminator * (f + t))
                for f, t in zip(self.__disc_train_loss_fake_epochs, self.__disc_train_loss_true_epochs)
            ]
            np.savez(
                os.path.join(self.log_dir, "lossValues_{:05d}.npz".format(ep_idx)),
                genLossTrain=self.__gen_train_loss_batches,
                genLossVal=self.__gen_val_loss_batches,
                discLossTrain_True=self.__disc_train_loss_true_batches,
                discLossTrain_Fake=self.__disc_train_loss_fake_batches,
                discLossVal=self.__disc_val_loss_batches,
                genLossTrainEpochs=self.__gen_train_loss_epochs,
                genPixelLossTrainEpochs=self.__gen_train_pixel_loss_epochs,
                genAdvLossTrainEpochs=self.__gen_train_adv_loss_epochs,
                genTvLossTrainEpochs=self.__gen_train_tv_loss_epochs,
                discLossTrainEpochs=disc_train_tot_epochs,
                discLossTrainTrueEpochs=self.__disc_train_loss_true_epochs,
                discLossTrainFakeEpochs=self.__disc_train_loss_fake_epochs,
                genLossValEpochs=self.__gen_val_loss_epochs,
                genPixelLossValEpochs=self.__gen_val_pixel_loss_epochs,
                genAdvLossValEpochs=self.__gen_val_adv_loss_epochs,
                genTvLossValEpochs=self.__gen_val_tv_loss_epochs,
                discLossValEpochs=self.__disc_val_loss_epochs,
            )

        for epoch in range(self.start_epoch, epochs):
            last_epoch = epoch
            if self.progress_plot_frequency and self.progress_plot_frequency > 0 and epoch % self.example_plot_frequency == 0:
                for example_input, example_target in test_ds.take(1):
                    self.generate_images(self.generator, example_input, example_target, epoch)

            train_pbar = tqdm(total=steps_per_epoch)
            train_pbar.set_description("Epoch {:05d}".format(epoch + 1))
            train_samples_in_epoch = 0

            for distributed_input in distributed_dataset:
                train_samples_in_epoch += 1
                gen_loss, _, disc_loss_real, disc_loss_fake, gen_pixel, gen_adv, gen_tv = (
                    self.distributed_train_step(distributed_input)
                )

                self.__disc_train_loss_true_batches.append(float(disc_loss_real))
                self.__disc_train_loss_fake_batches.append(float(disc_loss_fake))
                self.__gen_train_loss_batches.append(float(gen_loss))
                self.__gen_train_pixel_loss_batches.append(float(gen_pixel))
                self.__gen_train_adv_loss_batches.append(float(gen_adv))
                self.__gen_train_tv_loss_batches.append(float(gen_tv))
                train_bar_postfixDict = {
                    "g": "{:.4f}".format(self.__gen_train_loss_batches[-1]),
                    "dt": "{:.3f}".format(self.__disc_train_loss_true_batches[-1]),
                    "df": "{:.3f}".format(self.__disc_train_loss_fake_batches[-1]),
                }
                if len(self.__gen_val_loss_epochs) > 0:
                    train_bar_postfixDict["v"] = "{:.3f}".format(self.__gen_val_loss_epochs[-1])
                train_pbar.set_postfix(train_bar_postfixDict)
                train_pbar.update(1)
                self.__batch_counter += 1
            train_pbar.close()

            self.__gen_train_loss_epochs.append(
                float(np.mean(self.__gen_train_loss_batches[-train_samples_in_epoch:]))
            )
            self.__gen_train_pixel_loss_epochs.append(
                float(np.mean(self.__gen_train_pixel_loss_batches[-train_samples_in_epoch:]))
            )
            self.__gen_train_adv_loss_epochs.append(
                float(np.mean(self.__gen_train_adv_loss_batches[-train_samples_in_epoch:]))
            )
            self.__gen_train_tv_loss_epochs.append(
                float(np.mean(self.__gen_train_tv_loss_batches[-train_samples_in_epoch:]))
            )
            self.__disc_train_loss_true_epochs.append(
                float(np.mean(self.__disc_train_loss_true_batches[-train_samples_in_epoch:]))
            )
            self.__disc_train_loss_fake_epochs.append(
                float(np.mean(self.__disc_train_loss_fake_batches[-train_samples_in_epoch:]))
            )

            validation_samples_in_epoch = 0
            vds = test_ds.take(validation_steps) if validation_steps else test_ds
            for input_image, target in vds:
                gen_loss_val, disc_loss_val, gen_pixel_val, gen_adv_val, gen_tv_val = self.validationStep(
                    input_image["factorData"], target["out_matrixData"]
                )
                self.__gen_val_loss_batches.append(float(gen_loss_val))
                self.__gen_val_pixel_loss_batches.append(float(gen_pixel_val))
                self.__gen_val_adv_loss_batches.append(float(gen_adv_val))
                self.__gen_val_tv_loss_batches.append(float(gen_tv_val))
                self.__disc_val_loss_batches.append(float(disc_loss_val))
                validation_samples_in_epoch += 1
            self.__disc_val_loss_epochs.append(
                float(np.mean(self.__disc_val_loss_batches[-validation_samples_in_epoch:]))
            )
            self.__gen_val_loss_epochs.append(
                float(np.mean(self.__gen_val_loss_batches[-validation_samples_in_epoch:]))
            )
            self.__gen_val_pixel_loss_epochs.append(
                float(np.mean(self.__gen_val_pixel_loss_batches[-validation_samples_in_epoch:]))
            )
            self.__gen_val_adv_loss_epochs.append(
                float(np.mean(self.__gen_val_adv_loss_batches[-validation_samples_in_epoch:]))
            )
            self.__gen_val_tv_loss_epochs.append(
                float(np.mean(self.__gen_val_tv_loss_batches[-validation_samples_in_epoch:]))
            )

            val_pixel_ep = self.__gen_val_pixel_loss_epochs[-1]
            disc_train_total_ep = float(
                self.loss_weight_discriminator
                * (self.__disc_train_loss_true_epochs[-1] + self.__disc_train_loss_fake_epochs[-1])
            )
            log.info(
                "[EPOCH-LOSS] epoch=%d/%d | train_gen_total=%.6f, train_pixel=%.6f, train_adv=%.6f, train_tv=%.6f, train_disc_total=%.6f, train_disc_true=%.6f, train_disc_fake=%.6f | "
                "val_gen_total=%.6f, val_pixel=%.6f, val_adv=%.6f, val_tv=%.6f, val_disc_total=%.6f",
                epoch + 1,
                epochs,
                self.__gen_train_loss_epochs[-1],
                self.__gen_train_pixel_loss_epochs[-1],
                self.__gen_train_adv_loss_epochs[-1],
                self.__gen_train_tv_loss_epochs[-1],
                disc_train_total_ep,
                self.__disc_train_loss_true_epochs[-1],
                self.__disc_train_loss_fake_epochs[-1],
                self.__gen_val_loss_epochs[-1],
                val_pixel_ep,
                self.__gen_val_adv_loss_epochs[-1],
                self.__gen_val_tv_loss_epochs[-1],
                self.__disc_val_loss_epochs[-1],
            )

            self.__epoch_counter += 1

            if val_pixel_ep < best_val_pixel_loss - 1e-6:
                best_val_pixel_loss = val_pixel_ep
                best_epoch = epoch + 1
                patience_counter = 0
                best_weights = self.generator.get_weights()
                best_path = os.path.join(self.log_dir, "generator_best.keras")
                self.generator.save(filepath=best_path)
                msg_best = (
                    f"[CHECKPOINT] Epoch {epoch + 1}: val_pixel_loss improved to {best_val_pixel_loss:.6f} -> saved {best_path}"
                )
                log.info(msg_best)
                print(msg_best)
            else:
                patience_counter += 1
                msg_pat = (
                    f"[EARLY-STOPPING] Epoch {epoch + 1}: val_pixel_loss={val_pixel_ep:.6f} did not improve over "
                    f"best={best_val_pixel_loss:.6f} (epoch {best_epoch}); patience={patience_counter}/{early_stopping_patience}"
                )
                log.info(msg_pat)
                print(msg_pat)

            if self.progress_plot_frequency and self.progress_plot_frequency > 0 and (epoch + 1) % self.progress_plot_frequency == 0:
                utils.plotLoss(
                    pGeneratorLossValueLists=[self.__gen_train_loss_epochs, self.__gen_val_loss_epochs],
                    pDiscLossValueLists=[
                        [
                            self.loss_weight_discriminator * sum(x)
                            for x in zip(self.__disc_train_loss_fake_epochs, self.__disc_train_loss_true_epochs)
                        ],
                        self.__disc_train_loss_true_epochs,
                        self.__disc_train_loss_fake_epochs,
                        self.__disc_val_loss_epochs,
                    ],
                    pGeneratorLossNameList=["training", "validation"],
                    pDiscLossNameList=["train total", "train real", "train gen.", "valid. total"],
                    pFilename=self.progress_plot_name,
                    useLogscaleList=[True, False],
                )
                _save_loss_files(epoch)
                self.generator.save(filepath=os.path.join(self.log_dir, "generator_{:05d}.keras".format(epoch)))
                self.discriminator.save(filepath=os.path.join(self.log_dir, "discriminator_{:05d}.keras".format(epoch)))
                self.checkpoint.save(file_prefix=self.checkpoint_prefix)

            if early_stopping_patience is not None and early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
                stop_msg = (
                    f"[EARLY-STOPPING] Stopping early at epoch {epoch + 1}/{epochs} "
                    f"(no improvement in val_pixel_loss for {patience_counter} epochs; best={best_val_pixel_loss:.6f} at epoch {best_epoch})."
                )
                log.info(stop_msg)
                print(stop_msg)
                break

        if best_weights is not None:
            self.generator.set_weights(best_weights)
            restore_msg = (
                f"[MODEL-RESTORE] Restored best generator weights from epoch {best_epoch} (val_pixel_loss={best_val_pixel_loss:.6f})."
            )
            log.info(restore_msg)
            print(restore_msg)

        utils.plotLoss(
            pGeneratorLossValueLists=[self.__gen_train_loss_epochs, self.__gen_val_loss_epochs],
            pDiscLossValueLists=[
                [
                    self.loss_weight_discriminator * sum(x)
                    for x in zip(self.__disc_train_loss_fake_epochs, self.__disc_train_loss_true_epochs)
                ],
                self.__disc_train_loss_true_epochs,
                self.__disc_train_loss_fake_epochs,
                self.__disc_val_loss_epochs,
            ],
            pGeneratorLossNameList=["training", "validation"],
            pDiscLossNameList=["train total", "train real", "train gen.", "valid. total"],
            pFilename=self.progress_plot_name,
            useLogscaleList=[True, False],
        )
        _save_loss_files(last_epoch)
        self.generator.save(filepath=os.path.join(self.log_dir, "generator_{:05d}.keras".format(last_epoch)))
        self.generator.save(filepath=os.path.join(self.log_dir, "generator_final.keras"))
        self.discriminator.save(filepath=os.path.join(self.log_dir, "discriminator_{:05d}.keras".format(last_epoch)))

    def plotModels(self, pOutputPath: str, pFigureFileFormat: str):
        generatorPlotName = os.path.join(pOutputPath, "generatorModel.{:s}".format(pFigureFileFormat))
        discriminatorPlotName = os.path.join(pOutputPath, "discriminatorModel.{:s}".format(pFigureFileFormat))
        generatorEmbeddingPlotName = os.path.join(
            pOutputPath, "generatorEmbeddingModel.{:s}".format(pFigureFileFormat)
        )
        discriminatorEmbeddingPlotName = os.path.join(
            pOutputPath, "discriminatorEmbeddingModel.{:s}".format(pFigureFileFormat)
        )
        modelsToPlot = [
            (self.generator, generatorPlotName),
            (self.discriminator, discriminatorPlotName),
        ]
        if self.use_embedding and self.generator_embedding is not None and self.discriminator_embedding is not None:
            modelsToPlot.extend(
                [
                    (self.generator_embedding, generatorEmbeddingPlotName),
                    (self.discriminator_embedding, discriminatorEmbeddingPlotName),
                ]
            )
        for model, name in modelsToPlot:
            try:
                tf.keras.utils.plot_model(model, show_shapes=True, to_file=name)
            except (ImportError, OSError) as ex:
                msg = (
                    "skipping the architecture diagram {:s}: {:s}. "
                    "Install pydot and graphviz if you want it; training is unaffected."
                ).format(name, str(ex).split("\n")[0])
                print(msg)
                break

    def predict(self, test_ds, steps_per_record):
        predictedArray = []
        if self.generator is None:
            raise ValueError("Generator is None. Please call loadGenerator() first.")
        for i, batch in tqdm(enumerate(test_ds), desc="Predicting"):
            input_data = HiCCGAN._inputFromBatch(batch)
            predBatch = self.predictionStep(input_batch=input_data, training=False)
            val = predBatch.numpy()
            if val.ndim == 4 and val.shape[-1] == 1:
                val = np.squeeze(val, axis=-1)
            predictedArray.append(val)
            del predBatch, val
        if len(predictedArray) == 0:
            return np.array([])
        return np.concatenate(predictedArray, axis=0)

    def predict_stream(self, test_ds):
        if self.generator is None:
            raise ValueError("Generator is None. Please call loadGenerator() first.")
        for batch in test_ds:
            input_data = HiCCGAN._inputFromBatch(batch)
            val = self.predictionStep(input_batch=input_data, training=False).numpy()
            if val.ndim == 4 and val.shape[-1] == 1:
                val = np.squeeze(val, axis=-1)
            yield val

    def predict_stream_triu(self, test_ds, window_size):
        if self.generator is None:
            raise ValueError("Generator is None. Please call loadGenerator() first.")
        r, c = np.triu_indices(window_size)
        flat = tf.constant(r * window_size + c, dtype=tf.int32)

        @tf.function
        def _step(inp):
            out = self.predictionStep(input_batch=inp, training=False)
            if out.shape.rank == 4 and out.shape[-1] == 1:
                out = tf.squeeze(out, axis=-1)
            out = tf.reshape(out, [tf.shape(out)[0], window_size * window_size])
            return tf.cast(tf.gather(out, flat, axis=1), tf.float16)

        for batch in test_ds:
            input_data = HiCCGAN._inputFromBatch(batch)
            yield _step(input_data).numpy()

    @staticmethod
    def _inputFromBatch(batch):
        if isinstance(batch, (tuple, list)):
            if isinstance(batch[0], dict) and "factorData" in batch[0]:
                return batch[0]["factorData"]
            return batch[0]
        if isinstance(batch, dict):
            return batch.get("factorData", batch)
        return batch

    def predict_band(self, test_ds, window_size, matrix_size, flanking_size, window_starts=None):
        if self.generator is None:
            raise ValueError("Generator is None. Please call loadGenerator() first.")
        W = int(window_size)
        matrixSize = int(matrix_size)
        flanking = int(flanking_size)
        starts = None if window_starts is None else np.asarray(window_starts, dtype=np.int32)
        r, c = np.triu_indices(W)
        flatWindow = tf.constant((r * W + c).astype(np.int32))
        flatBase = tf.constant(((c - r).astype(np.int64) * matrixSize + r).astype(np.int32))

        band = tf.Variable(tf.zeros([W * matrixSize], dtype=tf.float32), trainable=False)

        @tf.function
        def _step(inp, offsets):
            out = self.predictionStep(input_batch=inp, training=False)
            if out.shape.rank == 4 and out.shape[-1] == 1:
                out = tf.squeeze(out, axis=-1)
            out = tf.reshape(out, [tf.shape(out)[0], W * W])
            tri = tf.cast(tf.gather(out, flatWindow, axis=1), tf.float32)
            idx = flatBase[tf.newaxis, :] + offsets[:, tf.newaxis]
            band.scatter_nd_add(tf.reshape(idx, [-1, 1]), tf.reshape(tri, [-1]))

        pos = 0
        usedStarts = []
        for batch in test_ds:
            input_data = HiCCGAN._inputFromBatch(batch)
            n = int(input_data.shape[0])
            if starts is None:
                offsets = np.arange(pos, pos + n, dtype=np.int32) + flanking
            else:
                if pos + n > starts.shape[0]:
                    raise ValueError(
                        "more samples in the dataset ({:d}+) than window starts ({:d})".format(
                            pos + n, starts.shape[0]
                        )
                    )
                offsets = starts[pos : pos + n] + flanking
            if int(offsets.max()) + W > matrixSize:
                raise ValueError(
                    "window at {:d} exceeds the {:d} bins of the chromosome".format(int(offsets.max()), matrixSize)
                )
            usedStarts.append(offsets)
            _step(input_data, tf.convert_to_tensor(offsets))
            pos += n
        if starts is not None and pos != starts.shape[0]:
            print(
                "Warning: predicted {:d} windows but {:d} starts were given".format(pos, starts.shape[0]),
                flush=True,
            )
        result = band.numpy().reshape(W, matrixSize)
        del band
        allStarts = np.concatenate(usedStarts) if usedStarts else np.zeros(0, dtype=np.int32)
        return result, allStarts

    @tf.function
    def predictionStep(self, input_batch, training=False):
        return self.generator(input_batch, training=training)

    def loadGenerator(self, trainedModelPath: str):
        """Load a trained cGAN generator model for prediction with diagnostics."""
        try:
            print(f"Attempting to load cGAN generator from: {trainedModelPath}")
            custom_layers = {
                "CustomReshapeLayer": CustomReshapeLayer,
                "SplitChromatinStreamsLayer": SplitChromatinStreamsLayer,
                "Pairwise2DEmbeddingLayer": Pairwise2DEmbeddingLayer,
                "Symmetrize2DLayer": Symmetrize2DLayer,
                "GroupNormalization": tf.keras.layers.GroupNormalization,
            }
            self.generator = tf.keras.models.load_model(
                filepath=trainedModelPath,
                custom_objects=custom_layers,
                safe_mode=False,
            )
            print("cGAN generator loaded successfully. Running diagnostics...")

            all_weights = self.generator.get_weights()
            if len(all_weights) > 0:
                total_weight_sum = np.sum([np.sum(np.abs(w)) for w in all_weights])
                has_nan = np.any([np.isnan(np.sum(w)) for w in all_weights])
                print(f" -> Total sum of weights: {total_weight_sum}")
                if has_nan:
                    raise ValueError("CRITICAL: The loaded generator contains NaN weights.")
                if total_weight_sum == 0:
                    raise ValueError("CRITICAL: All generator weights are ZERO.")
            print(" -> Diagnostics passed. Weights look valid.")
        except Exception as e:
            msg = f"Failed to load cGAN generator.\nDetail: {str(e)}"
            raise ValueError(msg)
