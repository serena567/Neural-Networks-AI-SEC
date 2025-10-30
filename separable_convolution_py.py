"""
Depthwise and Pointwise Convolution Implementation
Programming Assignment - Chapter 15: More Convolutions and Transfer Learning

This program implements both depthwise and pointwise convolutions with support
for various kernels and visualization capabilities.

Author: Student Name
Date: 2025
Course: Deep Learning / Neural Networks
"""

import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from typing import Tuple, Literal, Optional
import time
import os
import sys


class SeparableConvolution:
    """
    Implementation of Depthwise and Pointwise Convolutions
    
    This class provides methods to perform both types of separable convolutions
    commonly used in efficient CNN architectures like MobileNet and EfficientNet.
    
    Attributes:
        supported_types: List of supported convolution types
        verbose: Whether to print processing information
    
    Example:
        >>> conv = SeparableConvolution()
        >>> image = np.random.rand(64, 64, 3) * 255
        >>> kernel = conv.get_kernel('edge')
        >>> output, stats = conv.apply(image, kernel, conv_type='depthwise')
    """
    
    def __init__(self, verbose: bool = True):
        """
        Initialize the convolution processor
        
        Args:
            verbose: Whether to print processing information
        """
        self.supported_types = ['depthwise', 'pointwise']
        self.verbose = verbose
        
    def apply(
        self, 
        image: np.ndarray, 
        kernel: Optional[np.ndarray] = None, 
        conv_type: Literal['depthwise', 'pointwise'] = 'depthwise',
        stride: int = 1,
        padding: str = 'same'
    ) -> Tuple[np.ndarray, dict]:
        """
        Apply convolution based on the specified type (external flag)
        
        Args:
            image: Input image with shape (H, W, C) or (H, W)
            kernel: Convolution kernel for depthwise (ignored for pointwise)
            conv_type: 'depthwise' or 'pointwise' - EXTERNAL FLAG
            stride: Stride for convolution
            padding: 'same' or 'valid'
            
        Returns:
            Tuple of (output_image, statistics_dict)
            
        Raises:
            ValueError: If conv_type is not supported
        """
        if conv_type not in self.supported_types:
            raise ValueError(
                f"conv_type must be one of {self.supported_types}, "
                f"got '{conv_type}'"
            )
        
        # Ensure image has 3 dimensions (H, W, C)
        if image.ndim == 2:
            image = np.expand_dims(image, axis=-1)
        
        start_time = time.time()
        
        # External flag determines which convolution to apply
        if conv_type == 'depthwise':
            if kernel is None:
                kernel = self.get_kernel('identity')
            output, stats = self.depthwise_conv(image, kernel, stride, padding)
        else:  # pointwise
            output, stats = self.pointwise_conv(image, stride)
        
        end_time = time.time()
        stats['processing_time'] = end_time - start_time
        
        return output, stats
    
    def depthwise_conv(
        self, 
        image: np.ndarray, 
        kernel: np.ndarray,
        stride: int = 1,
        padding: str = 'same'
    ) -> Tuple[np.ndarray, dict]:
        """
        Depthwise Convolution: Apply filter independently to each channel
        
        In depthwise convolution, each input channel is convolved with its own
        set of filters (one filter per channel). This operation significantly
        reduces the number of parameters compared to standard convolution.
        
        Mathematical formulation:
            For each channel c:
                Output[:,:,c] = Input[:,:,c] ⊗ Kernel
        
        Args:
            image: Input image (H, W, C)
            kernel: 2D kernel (k, k) - same kernel applied to all channels
            stride: Stride for convolution
            padding: 'same' or 'valid'
            
        Returns:
            Tuple of (output_image, statistics_dict)
        """
        H, W, C = image.shape
        kH, kW = kernel.shape
        
        # Calculate padding
        if padding == 'same':
            pad_h = (kH - 1) // 2
            pad_w = (kW - 1) // 2
            padded = np.pad(
                image, 
                ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), 
                mode='edge'
            )
        else:  # valid
            padded = image
            pad_h = pad_w = 0
        
        # Calculate output dimensions
        out_H = (H + 2 * pad_h - kH) // stride + 1
        out_W = (W + 2 * pad_w - kW) // stride + 1
        
        # Initialize output
        output = np.zeros((out_H, out_W, C))
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"DEPTHWISE CONVOLUTION")
            print(f"{'='*60}")
            print(f"Input shape:  {image.shape}")
            print(f"Kernel shape: {kernel.shape}")
            print(f"Output shape: {output.shape}")
            print(f"Operation:    Each channel processed independently")
            print(f"Parameters:   {kH}×{kW}×{C} = {kH*kW*C}")
        
        # Count operations
        operations = 0
        
        # Apply convolution to each channel independently
        for c in range(C):
            for i in range(out_H):
                for j in range(out_W):
                    h_start = i * stride
                    w_start = j * stride
                    h_end = h_start + kH
                    w_end = w_start + kW
                    
                    # Extract patch from the image
                    patch = padded[h_start:h_end, w_start:w_end, c]
                    
                    # Apply kernel (element-wise multiplication and sum)
                    output[i, j, c] = np.sum(patch * kernel)
                    operations += kH * kW
        
        # Clip values to valid range [0, 255]
        output = np.clip(output, 0, 255)
        
        # Collect statistics
        stats = {
            'type': 'depthwise',
            'operations': operations,
            'parameters': kH * kW * C,
            'kernel_size': f'{kH}×{kW}×1',
            'input_shape': image.shape,
            'output_shape': output.shape
        }
        
        if self.verbose:
            print(f"Operations:   {operations:,}")
            print(f"{'='*60}\n")
        
        return output, stats
    
    def pointwise_conv(
        self, 
        image: np.ndarray,
        stride: int = 1,
        num_output_channels: Optional[int] = None
    ) -> Tuple[np.ndarray, dict]:
        """
        Pointwise Convolution: 1×1 convolution for channel-wise mixing
        
        Pointwise convolution uses 1×1 filters to mix information across channels.
        This is equivalent to applying a fully-connected layer at each spatial
        location independently.
        
        Mathematical formulation:
            Output[i,j,:] = W @ Input[i,j,:] + b
            where W is (C_out × C_in) weight matrix
        
        Args:
            image: Input image (H, W, C)
            stride: Stride (typically 1 for pointwise)
            num_output_channels: Number of output channels (default: same as input)
            
        Returns:
            Tuple of (output_image, statistics_dict)
        """
        H, W, C_in = image.shape
        C_out = num_output_channels if num_output_channels else C_in
        
        # Initialize 1×1 convolution weights
        # In practice, these would be learned during training
        # Here we use pre-defined transformations for demonstration
        np.random.seed(42)
        
        if C_out == C_in and C_in == 3:
            # RGB transformation weights
            weights = np.array([
                [0.299, 0.587, 0.114],  # Grayscale (luminance)
                [1.0, 0.0, 0.0],        # Red channel emphasis
                [0.0, 0.0, 1.0]         # Blue channel emphasis
            ]).T  # Shape: (C_in, C_out)
        else:
            # Random weights for other cases
            weights = np.random.randn(C_in, C_out) * 0.5
        
        # Initialize output
        output = np.zeros((H, W, C_out))
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"POINTWISE CONVOLUTION")
            print(f"{'='*60}")
            print(f"Input shape:  {image.shape}")
            print(f"Weights:      1×1×{C_in}×{C_out}")
            print(f"Output shape: {output.shape}")
            print(f"Operation:    Cross-channel feature mixing")
            print(f"Parameters:   {C_in}×{C_out} = {C_in*C_out}")
        
        # Count operations
        operations = 0
        
        # Apply 1×1 convolution at each spatial location
        for i in range(H):
            for j in range(W):
                # Extract pixel values across all channels
                pixel = image[i, j, :]  # Shape: (C_in,)
                
                # Mix channels using matrix multiplication (1×1 convolution)
                output[i, j, :] = np.dot(pixel, weights)
                operations += C_in * C_out
        
        # Clip values to valid range [0, 255]
        output = np.clip(output, 0, 255)
        
        # Collect statistics
        stats = {
            'type': 'pointwise',
            'operations': operations,
            'parameters': C_in * C_out,
            'kernel_size': f'1×1×{C_in}',
            'input_shape': image.shape,
            'output_shape': output.shape
        }
        
        if self.verbose:
            print(f"Operations:   {operations:,}")
            print(f"{'='*60}\n")
        
        return output, stats
    
    @staticmethod
    def get_kernel(kernel_type: str = 'edge', size: int = 3) -> np.ndarray:
        """
        Get predefined kernels for different image processing operations
        
        Args:
            kernel_type: Type of kernel ('edge', 'sharpen', 'blur', 'identity',
                        'sobel_x', 'sobel_y', 'emboss', 'gaussian')
            size: Kernel size (only 3×3 supported for predefined kernels)
            
        Returns:
            Kernel as numpy array with shape (size, size)
        
        Raises:
            ValueError: If kernel_type is unknown
        """
        kernels = {
            # Edge detection kernel (Laplacian)
            'edge': np.array([
                [-1, -1, -1],
                [-1,  8, -1],
                [-1, -1, -1]
            ], dtype=np.float32),
            
            # Sharpening kernel
            'sharpen': np.array([
                [ 0, -1,  0],
                [-1,  5, -1],
                [ 0, -1,  0]
            ], dtype=np.float32),
            
            # Box blur kernel (average filter)
            'blur': np.ones((3, 3), dtype=np.float32) / 9,
            
            # Identity kernel (no change)
            'identity': np.array([
                [0, 0, 0],
                [0, 1, 0],
                [0, 0, 0]
            ], dtype=np.float32),
            
            # Sobel X (horizontal edges)
            'sobel_x': np.array([
                [-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1]
            ], dtype=np.float32),
            
            # Sobel Y (vertical edges)
            'sobel_y': np.array([
                [-1, -2, -1],
                [ 0,  0,  0],
                [ 1,  2,  1]
            ], dtype=np.float32),
            
            # Emboss effect
            'emboss': np.array([
                [-2, -1, 0],
                [-1,  1, 1],
                [ 0,  1, 2]
            ], dtype=np.float32),
            
            # Gaussian blur approximation
            'gaussian': np.array([
                [1, 2, 1],
                [2, 4, 2],
                [1, 2, 1]
            ], dtype=np.float32) / 16
        }
        
        if kernel_type not in kernels:
            available = ', '.join(kernels.keys())
            raise ValueError(
                f"Unknown kernel type: '{kernel_type}'. "
                f"Available types: {available}"
            )
        
        return kernels[kernel_type]


def demonstrate_convolutions(
    image_path: str,
    kernel_type: str = 'edge',
    save_output: bool = True,
    output_filename: str = 'convolution_results.png'
) -> None:
    """
    Comprehensive demonstration of depthwise and pointwise convolutions
    
    This function loads an image, applies both types of convolutions using
    the external flag mechanism, visualizes the results, and prints detailed
    statistics for comparison.
    
    Args:
        image_path: Path to input image
        kernel_type: Type of kernel for depthwise convolution
        save_output: Whether to save output visualization
        output_filename: Name of output file
    """
    print("\n" + "="*70)
    print("SEPARABLE CONVOLUTION DEMONSTRATION")
    print("="*70)
    print(f"Input image: {image_path}")
    print(f"Kernel type: {kernel_type}\n")
    
    # Load and preprocess image
    try:
        image = Image.open(image_path)
    except FileNotFoundError:
        print(f"Error: Image file '{image_path}' not found.")
        print("Creating a synthetic test image...")
        image = create_test_image()
        image.save('test_image.png')
        print("✓ Saved test image as 'test_image.png'\n")
    
    # Resize for manageable processing time
    max_size = 256
    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    image_array = np.array(image).astype(np.float32)
    
    print(f"Image dimensions: {image_array.shape}")
    print(f"Image size: {image_array.shape[0]}×{image_array.shape[1]} pixels")
    print(f"Channels: {image_array.shape[2] if image_array.ndim == 3 else 1}\n")
    
    # Initialize convolution processor
    conv_processor = SeparableConvolution(verbose=True)
    
    # Get kernel
    kernel = conv_processor.get_kernel(kernel_type)
    print(f"Selected Kernel ({kernel_type}):")
    print(kernel)
    print()
    
    # Apply DEPTHWISE convolution using external flag
    print(">>> Applying DEPTHWISE convolution (flag='depthwise')...")
    depthwise_output, dw_stats = conv_processor.apply(
        image_array, 
        kernel, 
        conv_type='depthwise'  # External flag
    )
    
    # Apply POINTWISE convolution using external flag
    print(">>> Applying POINTWISE convolution (flag='pointwise')...")
    pointwise_output, pw_stats = conv_processor.apply(
        image_array, 
        kernel,
        conv_type='pointwise'  # External flag
    )
    
    # Calculate and print comparison statistics
    print_comparison_statistics(image_array, kernel, dw_stats, pw_stats)
    
    # Visualize results
    visualize_results(
        image_array, 
        depthwise_output, 
        pointwise_output,
        kernel_type,
        save_output,
        output_filename
    )


def print_comparison_statistics(
    image: np.ndarray,
    kernel: np.ndarray,
    dw_stats: dict,
    pw_stats: dict
) -> None:
    """
    Print detailed comparison statistics between different convolution types
    
    Compares depthwise, pointwise, depthwise separable (combined), and
    standard convolution in terms of operations and parameters.
    
    Args:
        image: Original image array
        kernel: Convolution kernel
        dw_stats: Depthwise convolution statistics
        pw_stats: Pointwise convolution statistics
    """
    H, W, C = image.shape
    k = kernel.shape[0]
    
    print("\n" + "="*70)
    print("COMPUTATIONAL COMPLEXITY ANALYSIS")
    print("="*70)
    
    # Depthwise separable (combined)
    ds_ops = dw_stats['operations'] + pw_stats['operations']
    ds_params = dw_stats['parameters'] + pw_stats['parameters']
    
    # Standard convolution (for comparison)
    standard_ops = H * W * k * k * C * C
    standard_params = k * k * C * C
    
    print(f"\n1. DEPTHWISE CONVOLUTION ({k}×{k}×1 per channel)")
    print(f"   Operations:     {dw_stats['operations']:>12,}")
    print(f"   Parameters:     {dw_stats['parameters']:>12,}")
    print(f"   Time:           {dw_stats['processing_time']:>12.4f} seconds")
    
    print(f"\n2. POINTWISE CONVOLUTION (1×1×{C})")
    print(f"   Operations:     {pw_stats['operations']:>12,}")
    print(f"   Parameters:     {pw_stats['parameters']:>12,}")
    print(f"   Time:           {pw_stats['processing_time']:>12.4f} seconds")
    
    print(f"\n3. DEPTHWISE SEPARABLE (Depthwise + Pointwise)")
    print(f"   Total Operations:  {ds_ops:>12,}")
    print(f"   Total Parameters:  {ds_params:>12,}")
    total_time = dw_stats['processing_time'] + pw_stats['processing_time']
    print(f"   Total Time:        {total_time:>12.4f} seconds")
    
    print(f"\n4. STANDARD CONVOLUTION (for comparison)")
    print(f"   Operations:     {standard_ops:>12,}")
    print(f"   Parameters:     {standard_params:>12,}")
    
    # Calculate efficiency gains
    ops_reduction = (1 - ds_ops / standard_ops) * 100
    params_reduction = (1 - ds_params / standard_params) * 100
    speedup = standard_ops / ds_ops
    
    print(f"\n5. EFFICIENCY GAINS")
    print(f"   Operations reduced by:  {ops_reduction:>6.2f}%")
    print(f"   Parameters reduced by:  {params_reduction:>6.2f}%")
    print(f"   Speedup factor:         {speedup:>6.2f}x")
    
    print("="*70 + "\n")


def visualize_results(
    original: np.ndarray,
    depthwise: np.ndarray,
    pointwise: np.ndarray,
    kernel_type: str,
    save: bool = True,
    filename: str = 'convolution_results.png'
) -> None:
    """
    Create visualization comparing original and processed images
    
    Args:
        original: Original image
        depthwise: Depthwise convolution output
        pointwise: Pointwise convolution output
        kernel_type: Name of kernel used
        save: Whether to save the figure
        filename: Output filename
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(original.astype(np.uint8))
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Depthwise output
    axes[1].imshow(depthwise.astype(np.uint8))
    axes[1].set_title(
        f'Depthwise Convolution\n(Kernel: {kernel_type})',
        fontsize=14,
        fontweight='bold'
    )
    axes[1].axis('off')
    
    # Pointwise output
    axes[2].imshow(pointwise.astype(np.uint8))
    axes[2].set_title(
        'Pointwise Convolution\n(1×1 Channel Mixing)',
        fontsize=14,
        fontweight='bold'
    )
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"✓ Visualization saved to '{filename}'")
    
    plt.show()


def create_test_image(size: int = 256) -> Image.Image:
    """
    Create a synthetic test image with various shapes and colors
    
    Args:
        size: Image size (width and height)
        
    Returns:
        PIL Image object with geometric shapes
    """
    # Create blank white image
    img = Image.new('RGB', (size, size), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw various geometric shapes
    draw.rectangle([50, 50, 150, 150], fill='red', outline='black', width=3)
    draw.ellipse([120, 120, 220, 220], fill='blue', outline='black', width=3)
    draw.polygon([(size//2, 20), (size-20, size-20), (20, size-20)], 
                 fill='green', outline='black')
    draw.line([0, 0, size, size], fill='yellow', width=5)
    draw.line([size, 0, 0, size], fill='purple', width=5)
    
    return img


def compare_all_kernels(image_path: str, save_path: str = 'all_kernels_comparison.png') -> None:
    """
    Apply all available kernels and display results in a grid
    
    Args:
        image_path: Path to input image
        save_path: Path to save the comparison image
    """
    # Load image
    image = Image.open(image_path)
    image.thumbnail((200, 200), Image.Resampling.LANCZOS)
    image_array = np.array(image).astype(np.float32)
    
    # Get all kernel types
    kernel_types = ['edge', 'sharpen', 'blur', 'sobel_x', 'sobel_y', 'emboss', 'gaussian']
    
    # Initialize processor (without verbose output)
    conv = SeparableConvolution(verbose=False)
    
    # Create subplot grid
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    # Original image
    axes[0].imshow(image_array.astype(np.uint8))
    axes[0].set_title('Original', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Apply each kernel using depthwise convolution
    for idx, kernel_type in enumerate(kernel_types):
        kernel = conv.get_kernel(kernel_type)
        output, _ = conv.apply(image_array, kernel, conv_type='depthwise')
        
        axes[idx + 1].imshow(output.astype(np.uint8))
        axes[idx + 1].set_title(kernel_type.replace('_', ' ').title(), 
                                fontsize=12, fontweight='bold')
        axes[idx + 1].axis('off')
    
    plt.suptitle('Depthwise Convolution with Different Kernels', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"✓ Kernel comparison saved to '{save_path}'")


# ==================== MAIN EXECUTION ====================

def main():
    """Main function to run the demonstration"""
    print("\n" + "="*70)
    print("DEPTHWISE AND POINTWISE CONVOLUTION")
    print("Programming Assignment - Chapter 15")
    print("="*70 + "\n")
    
    # Check if image path provided as command line argument
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        kernel_type = sys.argv[2] if len(sys.argv) > 2 else 'edge'
    else:
        # Use default or create test image
        image_path = 'test_image.png'
        kernel_type = 'edge'
        
        # Create test image if it doesn't exist
        if not os.path.exists(image_path):
            print("No image provided. Creating test image...")
            test_img = create_test_image()
            test_img.save(image_path)
            print(f"✓ Test image created: {image_path}\n")
    
    # Run main demonstration
    try:
        demonstrate_convolutions(
            image_path=image_path,
            kernel_type=kernel_type,
            save_output=True
        )
        
        # Optionally, compare all kernels
        print("\nGenerating comparison with all kernel types...")
        compare_all_kernels(image_path)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("DEMONSTRATION COMPLETE")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
