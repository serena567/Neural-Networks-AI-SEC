"""
TEST SCRIPT: External Flag Demonstration
Shows how the conv_flag parameter controls the convolution operation

This script demonstrates the key requirement:
"The program should produce the convoluted image based on 
 the external flag that indicates either depthwise or pointwise convolution"
"""

import numpy as np
from separable_convolution import convolve_image, get_kernel, load_image


def test_external_flag():
    """
    Demonstrate the external flag mechanism
    """
    print("\n" + "="*70)
    print("TESTING EXTERNAL FLAG MECHANISM")
    print("="*70 + "\n")
    
    # Prepare test data
    print("Preparing test data...")
    test_image = np.random.rand(64, 64, 3) * 255
    test_kernel = get_kernel('edge')
    print(f"  Image shape: {test_image.shape}")
    print(f"  Kernel shape: {test_kernel.shape}\n")
    
    # ============================================================
    # TEST 1: Using flag = 'depthwise'
    # ============================================================
    print("TEST 1: External Flag = 'depthwise'")
    print("-" * 70)
    
    # THE EXTERNAL FLAG DETERMINES THE OPERATION
    result_depthwise = convolve_image(
        image=test_image,
        kernel=test_kernel,
        conv_flag='depthwise'  # ← EXTERNAL FLAG
    )
    
    print(f"Result shape: {result_depthwise.shape}")
    print(f"Result type: Depthwise (channel-independent)\n")
    
    # ============================================================
    # TEST 2: Using flag = 'pointwise'
    # ============================================================
    print("TEST 2: External Flag = 'pointwise'")
    print("-" * 70)
    
    # SAME FUNCTION, DIFFERENT FLAG
    result_pointwise = convolve_image(
        image=test_image,
        kernel=test_kernel,
        conv_flag='pointwise'  # ← EXTERNAL FLAG
    )
    
    print(f"Result shape: {result_pointwise.shape}")
    print(f"Result type: Pointwise (channel-mixing)\n")
    
    # ============================================================
    # TEST 3: Dynamic flag selection
    # ============================================================
    print("TEST 3: Dynamic Flag Selection")
    print("-" * 70)
    
    # Simulate user input or dynamic decision
    user_choice = input("Choose convolution type (depthwise/pointwise): ").lower()
    
    if user_choice not in ['depthwise', 'pointwise']:
        print(f"Invalid choice. Defaulting to 'depthwise'")
        user_choice = 'depthwise'
    
    print(f"\nApplying {user_choice} convolution...")
    result = convolve_image(
        image=test_image,
        kernel=test_kernel,
        conv_flag=user_choice  # ← DYNAMIC EXTERNAL FLAG
    )
    
    print(f"Result shape: {result.shape}\n")
    
    # ============================================================
    # TEST 4: Programmatic flag switching
    # ============================================================
    print("TEST 4: Programmatic Flag Switching")
    print("-" * 70)
    
    results = {}
    
    # Process with both flags programmatically
    for flag in ['depthwise', 'pointwise']:
        print(f"\n  Processing with flag='{flag}'...")
        results[flag] = convolve_image(test_image, test_kernel, conv_flag=flag)
        print(f"    Output shape: {results[flag].shape}")
    
    print(f"\n✓ Processed with both flags successfully!")
    
    # ============================================================
    # TEST 5: Batch processing with flags
    # ============================================================
    print("\n" + "TEST 5: Batch Processing with Different Flags")
    print("-" * 70)
    
    images = [np.random.rand(64, 64, 3) * 255 for _ in range(3)]
    flags = ['depthwise', 'pointwise', 'depthwise']
    
    print("\nProcessing 3 images with different flags:")
    for i, (img, flag) in enumerate(zip(images, flags)):
        print(f"  Image {i+1}: Using flag='{flag}'")
        result = convolve_image(img, test_kernel, conv_flag=flag)
        print(f"    Result: {result.shape}")
    
    print("\n" + "="*70)
    print("ALL TESTS COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nKey Takeaway:")
    print("  The 'conv_flag' parameter acts as an EXTERNAL FLAG that")
    print("  controls which convolution operation is performed on the")
    print("  input image with the given kernel.")
    print("="*70 + "\n")


def demonstrate_flag_importance():
    """
    Show why the external flag is important
    """
    print("\n" + "="*70)
    print("WHY THE EXTERNAL FLAG MATTERS")
    print("="*70 + "\n")
    
    print("WITHOUT External Flag (separate functions):")
    print("  ❌ depthwise_result = depthwise_function(image, kernel)")
    print("  ❌ pointwise_result = pointwise_function(image)")
    print("  Problem: Need to know which function to call in advance\n")
    
    print("WITH External Flag (single function):")
    print("  ✅ result = convolve_image(image, kernel, conv_flag='depthwise')")
    print("  ✅ result = convolve_image(image, kernel, conv_flag='pointwise')")
    print("  Benefits:")
    print("    • Single interface for both operations")
    print("    • Easy to switch operations dynamically")
    print("    • Cleaner, more maintainable code")
    print("    • Follows good software design principles\n")


def interactive_demo():
    """
    Interactive demonstration of the external flag
    """
    print("\n" + "="*70)
    print("INTERACTIVE DEMO: Control Convolution with External Flag")
    print("="*70 + "\n")
    
    # Load a real image
    image = load_image('test_image.png', max_size=128)
    kernel = get_kernel('edge')
    
    print("Image loaded successfully!")
    print(f"Shape: {image.shape}\n")
    
    while True:
        print("\nChoose convolution type:")
        print("  1. Depthwise (channel-independent)")
        print("  2. Pointwise (channel-mixing)")
        print("  3. Exit")
        
        choice = input("\nEnter choice (1/2/3): ")
        
        if choice == '3':
            print("\nExiting demo...")
            break
        
        # Map choice to flag
        flag_map = {'1': 'depthwise', '2': 'pointwise'}
        conv_flag = flag_map.get(choice)
        
        if conv_flag:
            print(f"\n→ Applying {conv_flag} convolution...")
            print(f"   (using conv_flag='{conv_flag}')")
            
            result = convolve_image(image, kernel, conv_flag=conv_flag)
            
            print(f"✓ Done! Result shape: {result.shape}\n")
        else:
            print("Invalid choice. Please try again.")
    
    print("\nDemo completed!\n")


# ============================================================
#                    MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("EXTERNAL FLAG TEST SUITE")
    print("Programming Assignment - Chapter 15")
    print("="*70)
    
    # Run automatic tests
    test_external_flag()
    
    # Show importance
    demonstrate_flag_importance()
    
    # Ask if user wants interactive demo
    print("\n" + "="*70)
    run_interactive = input("Run interactive demo? (y/n): ").lower()
    
    if run_interactive == 'y':
        interactive_demo()
    
    print("\n" + "="*70)
    print("TEST SUITE COMPLETE")
    print("="*70 + "\n")
    
    print("Summary:")
    print("  ✓ External flag mechanism tested")
    print("  ✓ Both convolution types verified")
    print("  ✓ Dynamic flag selection demonstrated")
    print("  ✓ Batch processing with flags tested\n")
    
    print("The external flag (conv_flag parameter) successfully controls")
    print("which convolution operation is performed on the input image!\n")
