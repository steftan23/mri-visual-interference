import nibabel as nib
import matplotlib.pyplot as plt
import math
import numpy as np
from PIL import Image, ImageDraw, ImageStat
from skimage.filters import gabor

FILE_PATH = "/Users/steftan/Medphys/BigBrainMR_T1map_800um.nii.gz"  # file path name for loading ground truth
GABOR_FILTER_SPATIAL_FREQUENCY = 0.2  # specified in terms of cycles per pixel
LINE_GLYPH_LENGTH = 10  # length of line glyph in pixels


def fft(patches):
    """
    Performs the Fourier transform for a collection of selected image patches. It does this by first
    subtracting the mean intensity from each pixel in the image and creating a 2D Hanning window so
    as to remove sharp boundary discontinuities.

    Args:
        patches: dict

    Returns:
        fft_results: dict
    """
    fft_results = {}

    for name, patch in patches.items():
        patch_centred = patch - np.mean(
            patch
        )  # remove the average intensity from each pixel

        window = np.outer(
            np.hanning(patch.shape[0]), np.hanning(patch.shape[1])
        )  # create a 2D Hanning window

        fft = np.fft.fftshift(
            np.fft.fft2(patch_centred * window)
        )  # perform Fourier transform and shift zero frequency to the centre of the spectrum

        fft_results[name] = fft

    return fft_results


def visualise_patches(patches, fft_results):
    """
    Matplotlib visualisation of a collection of selected image patches and their Fourier transforms (with
    the centre representing zero spatial frequency).

    Args:
        patches: dict
        fft_results: dict

    Returns:
        fig: instance of class 'matplotlib.figure.Figure'
    """
    fig, ax = plt.subplots(2, 3)

    for i, (name, patch) in enumerate(patches.items()):
        ax[0, i].imshow(patch)
        ax[0, i].set_title(f"{name}")
        ax[0, i].axis("off")

        ax[1, i].imshow(
            np.log1p(np.abs(fft_results[name])), cmap="inferno"
        )  # log1p func is used to prevent excessive dominance of certain spatial frequencies
        ax[1, i].axis("off")

    fig.suptitle("Visualisation of patches and their Fourier transforms")
    fig.tight_layout()

    return fig


def calculate_position_coords(angle):
    """
    Calculates the starting and ending x-y coordinate pairs for a line glyph based on a given angle
    (in degrees). The angle is measured clockwise from the positive x-axis.

    Args:
        angle: float

    Returns:
        starting_coords: tuple
        ending_coords: tuple
    """
    centre_x, centre_y = 25, 25  # coordinates for centre of patch
    half_length = LINE_GLYPH_LENGTH / 2
    angle_rad = math.radians(angle)

    dx = half_length * math.cos(angle_rad)
    dy = half_length * math.sin(angle_rad)

    starting_coords = (centre_x - dx, centre_y - dy)
    ending_coords = (centre_x + dx, centre_y + dy)

    return starting_coords, ending_coords


def generate_glyph(width_configurations, angular_configurations, patches):
    """
    Given a collection of image patches, superimposes a line glyph of a given angular orientation and
    width onto each patch. The intensity of the line glyph is set to be half a standard deviation higher
    than the local mean intensity of the image patch, so as to keep the relative contrast constant.
    The angle is measured clockwise from the positive x-axis. The possible angular orientations and
    widths of the line glyph are based on the inputs. The modified image patches are then stored in a dict.

    Args:
        width_configurations: list
        angular_configurations: list
        patches: dict

    Returns:
        patches_modified: dict
    """
    patches_modified = {}

    for name, patch in patches.items():
        patches_modified[name] = []
        line_fill_intensity = np.mean(patch) + 0.5 * np.std(
            patch
        )  # calculate fill intensity for line glyph

        for width in width_configurations:
            for angle in angular_configurations:
                glyph_mask = Image.new(
                    "1", (patch.shape[1], patch.shape[0]), 0
                )  # create a blank binary mask for drawing the glyph

                draw = ImageDraw.Draw(glyph_mask)  # create drawing object

                starting_coords, ending_coords = calculate_position_coords(angle)

                draw.line(
                    [starting_coords, ending_coords],
                    fill=1,
                    width=width,
                )

                mask_array = np.array(
                    glyph_mask, dtype=bool
                )  # convert the PIL binary mask into np array

                modified_patch = patch.copy()
                modified_patch[mask_array] = line_fill_intensity

                patches_modified[name].append(
                    {
                        "Width": width,
                        "Angle": angle,
                        "Modified patch": modified_patch,
                    }
                )

    return patches_modified


def calculate_gabor_filter_angle(glyph_angular_orientation):
    """
    Calculates the Gabor filter angle (in radians) that would correspond to the angular orientation of
    the line glyph.

    Args:
        glyph_angular_orientation: float

    Returns:
        gabor_filter_angle: float
    """
    glyph_angle_rad = math.radians(glyph_angular_orientation)
    gabor_filter_angle = (glyph_angle_rad + np.pi / 2) % np.pi

    return gabor_filter_angle


def calculate_gabor_energy(image_array, filter_angle):
    """
    Applies a Gabor filter of a given spatial frequency and angle to a numpy image array and calculates
    the corresponding Gabor energy.

    Args:
        image_array: numpy array
        filter_angle: float

    Returns:
        gabor_energy: float
    """
    real_component, imaginary_component = gabor(
        image_array, GABOR_FILTER_SPATIAL_FREQUENCY, filter_angle
    )

    gabor_energy = real_component**2 + imaginary_component**2
    return gabor_energy


def background_energy_stddev(original_patch, filter_angle):
    """
    Calculates the standard deviation in the Gabor energy for the central (30 x 30) pixels region
    of an image patch. This region excludes an area that is defined to contain the line glyph.

    Args:
        original_patch: numpy array
        filter_angle: float

    Returns:
        background_stddev: float
    """
    original_patch_energy = calculate_gabor_energy(original_patch, filter_angle)

    background_mask = np.zeros(original_patch.shape, dtype=bool)
    background_mask[10:40, 10:40] = True  # include outer (30 x 30) pixels region
    background_mask[18:32, 18:32] = False  # exclude inner (14 x 14) pixels region

    background_energy = original_patch_energy[background_mask]
    background_stddev = np.std(background_energy)

    return background_stddev


def calculate_energy_change(original_patch, modified_patch, filter_angle):
    """
    Calculates the change in Gabor energy response caused by the addition of a line glyph
    for a Gabor filter of a fixed frequency (defined at the beginning of the script) and
    angular orientation corresponding to that of the glyph. The energy change is calculated
    by determining the difference in the mean value of the Gabor energy for the original
    image patch versus the modified image patch with the glyph added.

    Args:
        original_patch: numpy array
        modified_patch: numpy array
        filter_angle: float

    Returns:
        energy_change: float
    """
    original_patch_energy = calculate_gabor_energy(original_patch, filter_angle)
    modified_patch_energy = calculate_gabor_energy(modified_patch, filter_angle)

    original_path_mean_energy = np.mean(original_patch_energy[18:32, 18:32])
    modified_patch_mean_energy = np.mean(modified_patch_energy[18:32, 18:32])

    energy_change = np.abs(modified_patch_mean_energy - original_path_mean_energy)

    return energy_change


def calculate_CNR(energy_change, background_stddev):
    """
    Calculates the contrast-to-noise ratio (CNR).

    Args:
        energy_change: float
        background_stddev: float

    Returns:
        CNR: float
    """
    CNR = energy_change / background_stddev

    return CNR


def plot_CNR_against_orientation(
    width_configurations, angular_configurations, patches, patches_modified
):
    """
    Plots the CNR against angular configuration for line glyphs of various widths. For each image
    patch, it also stores the relevant CNR values into an array, with the rows representing the
    width configurations and columns representing the angular configurations.

    Args:
        width_configurations: list
        angular_configuratinos: list
        patches: dict
        patches_modified: dict

    Returns:
        CNR_dataset: dict
        fig: instance of class 'matplotlib.figure.Figure'
    """
    fig, axes = plt.subplots(1, 3, layout="constrained")

    CNR_dataset = {}

    for i, (patch_name, original_patch) in enumerate(patches.items()):
        patch_CNR_values = np.zeros(
            (len(width_configurations), len(angular_configurations))
        )

        for width_index, width in enumerate(width_configurations):
            CNR_values = []

            for angle_index, angle in enumerate(angular_configurations):
                modified_patch_dict = next(
                    item
                    for item in patches_modified[patch_name]
                    if item["Width"] == width and item["Angle"] == angle
                )

                modified_patch = modified_patch_dict["Modified patch"]
                gabor_filter_angle = calculate_gabor_filter_angle(angle)

                background_stddev = background_energy_stddev(
                    original_patch,
                    gabor_filter_angle,
                )
                energy_change = calculate_energy_change(
                    original_patch,
                    modified_patch,
                    gabor_filter_angle,
                )
                CNR = calculate_CNR(energy_change, background_stddev)

                CNR_values.append(CNR)
                modified_patch_dict["CNR"] = CNR
                patch_CNR_values[width_index, angle_index] = CNR

            axes[i].plot(
                angular_configurations,
                np.array(CNR_values),
                label=f"{width}-pixel width",
            )

        CNR_dataset[patch_name] = patch_CNR_values

        axes[i].set_title(patch_name)
        axes[i].set_xlabel("Glyph orientation (degrees)")
        axes[i].grid(True, alpha=0.3)

    axes[0].set_ylabel("CNR")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.suptitle("Contrast-to-noise ratio (CNR) against glyph orientation")
    fig.legend(handles, labels, loc="outside lower center")

    return CNR_dataset, fig


def plot_CNR_against_width(width_configurations, angular_configurations, CNR_dataset):
    """
    Using the CNR dataset obtained from the function plot_CNR_against_orientation(), plots the CNR
    against width for line glyphs of various angular orientations.

    Args:
        width_configurations: list
        angular_configurations: list
        CNR_dataset: dict

    Returns:
        fig: instance of class 'matplotlib.figure.Figure'
    """
    fig, axes = plt.subplots(1, 3, layout="constrained")

    for i, (patch_name, patch_CNR_values) in enumerate(CNR_dataset.items()):
        for angle_index, angle in enumerate(angular_configurations):
            CNR_values = CNR_dataset[patch_name][:, angle_index]

            axes[i].plot(
                width_configurations, CNR_values, label=f"{angle}-degree rotation"
            )

        axes[i].set_title(patch_name)
        axes[i].set_xlabel("Width (pixels)")
        axes[i].grid(True, alpha=0.3)

    axes[0].set_ylabel("CNR")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.suptitle("Contrast-to-noise ratio (CNR) against glyph width")
    fig.legend(handles, labels, loc="outside lower center")

    return fig


def plot_visual_interference_heatmap(
    width_configurations, angular_configurations, CNR_dataset
):
    """
    For a collection of image patches, plots the heatmap of CNR values against both width and angular orientation
    of the line glyph.

    Args:
        width_configurations: list
        angular_configurations: list
        CNR_dataset: dict

    Returns:
        figures: dict containing objects of class 'matplotlib.figure.Figure'
    """
    figures = {}

    for patch_name, patch_CNR_values in CNR_dataset.items():
        fig, ax = plt.subplots()

        heatmap = ax.imshow(patch_CNR_values, cmap="viridis", aspect="auto")

        colour_bar = fig.colorbar(heatmap)
        colour_bar.set_label("CNR value")

        ax.set_xticks(
            np.arange(len(angular_configurations)), labels=angular_configurations
        )
        ax.set_yticks(np.arange(len(width_configurations)), labels=width_configurations)
        ax.set_xlabel("Glyph orientation (degrees)")
        ax.set_ylabel("Width (pixels)")
        ax.set_title(f"Contrast-to-noise ratio (CNR) Heatmap for {patch_name}")

        for row in range(len(width_configurations)):
            for col in range(len(angular_configurations)):
                ax.text(
                    col,
                    row,
                    f"{patch_CNR_values[row, col]:.3f}",
                    ha="center",
                    va="center",
                    color="white",
                )

        fig.tight_layout()

        figures[patch_name] = fig

    return figures


def main():
    """
    Loads the ground truth from a NIB file and chooses an arbitrary slice to work with. Define three selected
    image patches of dimensions (50 x 50) pixels and store them in a dict. Find the Fourier transforms for
    each image patch, then visualise the patches alongside their Fourier transforms.

    Define a list of possible widths and angular orientations for the line glyph. Superimpose all possible
    orientations of the line glyph onto each patch. For each configuration, calculate the corresponding
    CNR value. Present the results in the form of a plot showing CNR against width / angular orientation of
    the line glyph for each patch, as well as a heatmap.

    Returns:
        None
    """
    ground_truth_NIFTI = nib.load(FILE_PATH)

    ground_truth = ground_truth_NIFTI.get_fdata()
    ground_truth = ground_truth[:, :, 100]  # choose one arbitrary slice

    # (50 x 50) pixels patch
    patch_1 = ground_truth[50:100, 100:150]
    patch_2 = ground_truth[75:125, 50:100]
    patch_3 = ground_truth[100:150, 150:200]

    patches = {"Patch 1": patch_1, "Patch 2": patch_2, "Patch 3": patch_3}

    fft_results = fft(patches)

    fig_1 = visualise_patches(patches, fft_results)

    width_configurations = np.arange(1, 6)
    angular_configurations = np.linspace(
        0, 180, 4, endpoint=False
    )  # angle clockwise from positive x-axis

    # Superimpose the visual glyph onto each patch
    patches_modified = generate_glyph(
        width_configurations, angular_configurations, patches
    )

    CNR_dataset, fig_2 = plot_CNR_against_orientation(
        width_configurations, angular_configurations, patches, patches_modified
    )

    plot_CNR_against_width(width_configurations, angular_configurations, CNR_dataset)

    fig_3 = plot_visual_interference_heatmap(
        width_configurations, angular_configurations, CNR_dataset
    )

    plt.show()


if __name__ == "__main__":
    main()
