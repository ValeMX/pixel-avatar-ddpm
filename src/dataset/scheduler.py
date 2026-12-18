import numpy as np
import torch


class Scheduler:
    """Scheduler class for managing the forward (noising) and reverse (denoising) processes of a diffusion model.

    This class is responsible for generating the noise schedule, adding noise to the original samples
    during training, and removing noise step by step during inference. Two noise schedules are supported:

    - "linear": a "scaled linear" schedule, where the betas are linearly spaced between the square roots
      of beta_start and beta_end and then squared. Compared to a plain linear schedule, this keeps the
      betas smaller for the early timesteps and leaves slightly more signal at the final timestep.
    - "cosine": the cosine schedule from Nichol & Dhariwal (2021), where alpha_cumprod follows a squared
      cosine curve and the betas are derived from it and clipped to beta_max.
    """

    def __init__(
        self,
        generator: torch.Generator,
        training_steps: int,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        beta_max: float = 0.999,
        type: str = "linear",
        s=0.008,
    ) -> None:
        """Initialize the Scheduler with the specified parameters and compute the noise schedule.

        Args:
            generator (torch.Generator): A PyTorch random number generator for reproducibility.
            training_steps (int): The total number of training steps for the diffusion model.
            beta_start (float): The starting value of beta for the noise schedule. Default is 1e-4.
            beta_end (float): The ending value of beta for the noise schedule. Default is 0.02.
            beta_max (float): The maximum value of beta for the cosine noise schedule. Default is 0.999.
            type (str): The type of noise schedule to use, either "linear" (scaled linear) or "cosine". Default is "linear".
            s (float): The value of s for the cosine noise schedule. Default is 0.008.
        """
        self.generator = generator
        self.training_steps = training_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_max = beta_max
        self.type = type
        self.s = s

        if self.type == "linear":
            # Scaled linear schedule: betas are linearly spaced between the square roots
            # of the start and end values, then squared. This keeps the betas smaller
            # in the early timesteps compared to a plain linear schedule.
            self.betas = (
                torch.linspace(
                    beta_start**0.5, beta_end**0.5, training_steps, dtype=torch.float32
                )
                ** 2
            )

            self.alphas = 1.0 - self.betas
            self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        elif self.type == "cosine":
            # Cosine schedule: alpha_cumprod(t) = f(t) / f(0), with f(t) = cos^2(((t/T + s) / (1 + s)) * pi/2).
            # The betas are then recovered as beta_t = 1 - alpha_cumprod(t) / alpha_cumprod(t-1).
            steps = training_steps + 1
            t = (
                torch.linspace(0, training_steps, steps, dtype=torch.float32)
                / training_steps
            )

            f_t = torch.cos(((t + s) / (1.0 + s)) * (np.pi / 2.0)) ** 2
            alphas_cumprod = f_t / f_t[0]
            betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])

            # Clip the betas to avoid numerical instability as t -> T, then recompute
            # alphas_cumprod from the clipped betas so that they stay consistent.
            self.betas = torch.clamp(betas, max=beta_max).to(torch.float32)
            self.alphas = 1.0 - self.betas
            self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        self.one = torch.tensor(1.0)

        # Default timesteps sequence for denoising (training_steps - 1 -> 0).
        # It can be replaced by a shorter sequence with set_inference_timesteps.
        self.timesteps = torch.from_numpy(np.arange(0, training_steps)[::-1].copy())

    def add_noise(
        self,
        original_samples: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Adds noise to the original samples based on the specified timesteps.

        Args:
            original_samples (torch.Tensor): The original samples to which noise will be added.
            timesteps (torch.Tensor): The timesteps at which to add noise.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple containing the noisy samples and the generated noise.
        """

        alphas_cumprod = self.alphas_cumprod.to(
            device=original_samples.device, dtype=original_samples.dtype
        )

        timesteps = timesteps.to(original_samples.device)

        alphas_cumprod_sqrt = alphas_cumprod[timesteps] ** 0.5
        alphas_cumprod_sqrt = alphas_cumprod_sqrt.flatten()

        # Ensure that the shape of alphas_cumprod_sqrt matches the shape of original_samples for broadcasting
        while len(alphas_cumprod_sqrt.shape) < len(original_samples.shape):
            alphas_cumprod_sqrt = alphas_cumprod_sqrt.unsqueeze(-1)

        alphas_cumprod_sqrt_one_minus = (1 - alphas_cumprod[timesteps]) ** 0.5
        alphas_cumprod_sqrt_one_minus = alphas_cumprod_sqrt_one_minus.flatten()

        # Ensure that the shape of alphas_cumprod_sqrt_one_minus matches the shape of original_samples for broadcasting
        while len(alphas_cumprod_sqrt_one_minus.shape) < len(original_samples.shape):
            alphas_cumprod_sqrt_one_minus = alphas_cumprod_sqrt_one_minus.unsqueeze(-1)

        # Generate noise and add it to the original samples based on the computed alphas
        noise = torch.randn(
            original_samples.shape,
            generator=self.generator,
            device=original_samples.device,
            dtype=original_samples.dtype,
        )

        # Compute the noisy samples by combining the original samples and the generated noise
        # using the computed alphas for the specified timesteps.
        # The formula used is: x_noisy = sqrt(alpha_cumprod) * x_original + sqrt(1 - alpha_cumprod) * noise
        noisy_samples = (
            alphas_cumprod_sqrt * original_samples
            + alphas_cumprod_sqrt_one_minus * noise
        )

        return noisy_samples, noise

    def remove_noise(
        self,
        timestep: int,
        noisy_sample: torch.Tensor,
        predicted_noise: torch.Tensor,
    ) -> torch.Tensor:
        """
        Performs one reverse diffusion step, from x_t to x_prev, given the noise predicted by the model.

        First, the predicted original sample (x_0) is computed from the noisy sample and the predicted noise.
        Then, the previous sample (x_prev) is drawn from the posterior q(x_prev | x_t, x_0), a normal
        distribution with mean µ_t and variance σ_t^2, where µ_t is a weighted combination of the predicted
        original sample and the current sample, and σ_t^2 = (1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t) * beta_t.
        Here x_prev is the sample at the previous timestep in self.timesteps, which may be more than one
        training step away when fewer inference steps are used: alpha_t and beta_t are therefore computed
        from the ratio of the cumulative products of the two timesteps.

        Args:
            timestep (int): The current timestep t (must belong to self.timesteps).
            noisy_sample (torch.Tensor): The noisy sample x_t.
            predicted_noise (torch.Tensor): The noise predicted by the model for x_t.

        Returns:
            torch.Tensor: The sample at the previous timestep (x_prev).
        """
        t = timestep
        prev_t = self._get_previous_timestep(t)

        # 1. Retrieve the cumulative products of alphas for the current and previous timesteps
        # (alpha_cumprod_prev = 1 when there is no previous timestep), and derive alpha_t and beta_t
        # for the step from t to prev_t.
        alphas_cumprod = self.alphas_cumprod.to(
            device=noisy_sample.device, dtype=noisy_sample.dtype
        )

        alpha_cumprod_t = alphas_cumprod[t]
        alpha_cumprod_t_prev = (
            alphas_cumprod[prev_t]
            if prev_t >= 0
            else self.one.to(noisy_sample.device, dtype=noisy_sample.dtype)
        )

        beta_cumprod_t = 1 - alpha_cumprod_t
        current_alpha_t = alpha_cumprod_t / alpha_cumprod_t_prev
        current_beta_t = 1 - current_alpha_t

        # 2. Compute the predicted original sample (x_0) from the noisy sample and the predicted noise.
        # Knowing that the formula used for adding noise is:
        # x_noisy = sqrt(alpha_cumprod) * x_original + sqrt(1 - alpha_cumprod) * noise
        # We can rearrange this formula to solve for x_original (predicted original sample):
        # x_original = (x_noisy - sqrt(1 - alpha_cumprod) * noise) / sqrt(alpha_cumprod)
        pred_original_sample = (
            noisy_sample - (beta_cumprod_t**0.5) * predicted_noise
        ) / (alpha_cumprod_t**0.5)

        # Clamp the predicted original sample to [-1, 1], the range in which the images are normalized.
        # At high timesteps, the division by sqrt(alpha_cumprod_t) can amplify errors in the predicted noise
        # and push x_0 outside the valid range; clamping keeps the sampling process stable.
        pred_original_sample = pred_original_sample.clamp(-1.0, 1.0)

        # 3. Compute the mean (µ_t) of the posterior for the previous sample (x_prev).
        # The formula for the mean (µ_t) is:
        # µ_t = pred_original_sample_coeff * x_0 + current_sample_coeff * x_t

        # The coefficient for the predicted original sample is:
        # pred_original_sample_coeff = (sqrt(alpha_cumprod_t_prev) * beta_t) / beta_cumprod_t
        pred_original_sample_coeff = (
            alpha_cumprod_t_prev ** (0.5) * current_beta_t / beta_cumprod_t
        )

        # The coefficient for the current sample is:
        # current_sample_coeff = (sqrt(alpha_t) * (1 - alpha_cumprod_t_prev)) / beta_cumprod_t
        current_sample_coeff = (
            current_alpha_t ** (0.5) * (1 - alpha_cumprod_t_prev) / beta_cumprod_t
        )

        # Compute the mean (µ_t) of the posterior for the previous sample (x_prev).
        pred_prev_sample = (
            pred_original_sample_coeff * pred_original_sample
            + current_sample_coeff * noisy_sample
        )

        # 4. Compute the variance (σ_t^2) of the posterior for the previous sample (x_prev).
        # The formula for the variance (σ_t^2) is:
        # σ_t^2 = (1 - alpha_cumprod_t_prev) / (1 - alpha_cumprod_t) * beta_t
        # Note: noise is added only if we are not at the last timestep (t = 0),
        # so that the final output is the predicted mean without extra noise.
        variance = 0
        if t > 0:
            variance = (1 - alpha_cumprod_t_prev) / beta_cumprod_t * current_beta_t

            # Clamp the variance to a small positive value to avoid numerical instability.
            variance = torch.clamp(variance, min=1e-20)
            # Compute the standard deviation (σ_t) from the variance (σ_t^2).
            variance **= 0.5

            # Sample standard Gaussian noise, to be scaled by the standard deviation (σ_t).
            noise = torch.randn(
                predicted_noise.shape,
                generator=self.generator,
                device=predicted_noise.device,
                dtype=predicted_noise.dtype,
            )

            # Scale the noise by the standard deviation (σ_t) to obtain the stochastic term σ_t * noise.
            variance = variance * noise

        # Compute the previous sample (x_prev) by adding the stochastic term to the mean (µ_t):
        # x_prev = µ_t + σ_t * noise
        pred_prev_sample = pred_prev_sample + variance

        return pred_prev_sample

    def set_inference_timesteps(self, inference_steps: int = 50) -> None:
        """Set the timesteps for inference based on the specified number of inference steps.

        During inference, the model can use fewer timesteps than during training.
        This method generates a decreasing sequence of inference_steps timesteps, evenly spaced
        between training_steps - 1 and 0 and rounded to the nearest integer.

        Args:
            inference_steps (int): The number of inference steps to use for denoising. It should not
                exceed training_steps, otherwise rounding produces duplicate timesteps. Default is 50.
        """

        self.inference_steps = inference_steps

        self.timesteps = (
            torch.linspace(
                self.training_steps - 1,
                0,
                inference_steps,
                dtype=torch.float64,
            )
            .round()
            .to(torch.long)
        )

    def set_generator(self, generator: torch.Generator) -> None:
        """Set the random number generator for the Scheduler.

        This method allows you to set a new random number generator for the Scheduler,
        which will be used for generating noise during the denoising process.

        Args:
            generator (torch.Generator): A PyTorch random number generator for reproducibility.
        """
        self.generator = generator

    def _get_previous_timestep(self, timestep: int) -> int:
        """Get the previous timestep for the given timestep during inference.

        This method looks up the current timestep in self.timesteps and returns the one that follows it
        in the denoising sequence (i.e. the next, smaller timestep).

        Args:
            timestep (int): The current timestep (must belong to self.timesteps).

        Returns:
            int: The previous timestep, or -1 if the current timestep is the last one in the sequence.
        """
        t = timestep
        indices = (self.timesteps == t).nonzero(as_tuple=True)[0]

        idx = int(indices[0])
        if idx + 1 < len(self.timesteps):
            return int(self.timesteps[idx + 1])

        return -1
