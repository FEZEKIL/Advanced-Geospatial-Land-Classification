#!/usr/bin/env python
"""
Project launcher script for the Advanced Geospatial Classification project.

This script helps you run different versions of the application and serves as a starting point
for potential employers to understand and run your project.
"""

import subprocess
import sys
import os
from pathlib import Path

def show_menu():
    print("\n" + "="*60)
    print("  ADVANCED GEOSPATIAL CLASSIFICATION PROJECT")
    print("="*60)
    print("\nChoose an option:")
    print("1. Run CNN-Enhanced Application (Most Advanced - Recommended)")
    print("2. Run Advanced Application (Traditional Methods)")
    print("3. Run Basic Application")
    print("4. Show Project Features")
    print("5. Show Documentation")
    print("6. Exit")
    print()

def run_cnn_enhanced_app():
    print("\n🚀 Launching CNN-Enhanced Geospatial Classification App...")
    print("   Access at: http://127.0.0.1:7862")
    print("   Press Ctrl+C to stop the server\n")
    
    try:
        subprocess.run([sys.executable, "cnn_enhanced_app.py"])
    except KeyboardInterrupt:
        print("\n🛑 Server stopped.")
    except FileNotFoundError:
        print("❌ cnn_enhanced_app.py not found!")
    except Exception as e:
        print(f"❌ Error running application: {e}")

def run_advanced_app():
    print("\n🚀 Launching Advanced Geospatial Classification App...")
    print("   Access at: http://127.0.0.1:7861")
    print("   Press Ctrl+C to stop the server\n")
    
    try:
        subprocess.run([sys.executable, "advanced_app.py"])
    except KeyboardInterrupt:
        print("\n🛑 Server stopped.")
    except FileNotFoundError:
        print("❌ advanced_app.py not found!")
    except Exception as e:
        print(f"❌ Error running application: {e}")

def run_basic_app():
    print("\n🚀 Launching Basic Geospatial Classification App...")
    print("   Access at: http://127.0.0.1:7860")
    print("   Press Ctrl+C to stop the server\n")
    
    try:
        subprocess.run([sys.executable, "app.py"])
    except KeyboardInterrupt:
        print("\n🛑 Server stopped.")
    except FileNotFoundError:
        print("❌ app.py not found!")
    except Exception as e:
        print(f"❌ Error running application: {e}")

def run_advanced_app_old():
    print("\n🚀 Launching Advanced Geospatial Classification App...")
    print("   Access at: http://127.0.0.1:7861")
    print("   Press Ctrl+C to stop the server\n")
    
    try:
        subprocess.run([sys.executable, "advanced_app.py"])
    except KeyboardInterrupt:
        print("\n🛑 Server stopped.")
    except FileNotFoundError:
        print("❌ advanced_app.py not found!")
    except Exception as e:
        print(f"❌ Error running application: {e}")

def show_features():
    print("\n" + "🔍" * 20 + " PROJECT FEATURES " + "🔍" * 20)
    try:
        with open("showcase_features.py", "r") as f:
            content = f.read()
            # Just show the key features without running the script
            print("\nKEY TECHNICAL FEATURES:")
            print("• Advanced NDVI (Normalized Difference Vegetation Index) calculation")
            print("• Texture analysis using Laplacian variance") 
            print("• Multi-feature classification algorithm")
            print("• 6-panel comprehensive visualization dashboard")
            print("• Professional Gradio web interface")
            print("• Confidence scoring for predictions")
            print("• JSON structured data output")
            print("• Scientific approach to geospatial analysis")
            print("• Full-stack development (backend + frontend)")
            print("\n🎯 PORTFOLIO VALUE:")
            print("   This project demonstrates expertise in:")
            print("   • Computer Vision and Image Processing")
            print("   • Scientific Computing with Python")
            print("   • Machine Learning and Pattern Recognition")
            print("   • Deep Learning with PyTorch")
            print("   • Synthetic Data Generation for Training")
            print("   • Web Application Development")
            print("   • Data Visualization")
            print("   • Geospatial Analysis")
            print("   • Professional Software Engineering Practices")
            print()

    except FileNotFoundError:
        print("❌ showcase_features.py not found!")

def show_documentation():
    print("\n" + "📚" * 20 + " DOCUMENTATION " + "📚" * 20)
    try:
        with open("PORTFOLIO_GUIDE.md", "r") as f:
            content = f.read()
            print("\nFor complete documentation, see PORTFOLIO_GUIDE.md")
            print("Key sections include:")
            print("• Technical Skills Demonstrated")
            print("• Key Features")
            print("• Technical Challenges Solved")
            print("• Portfolio Talking Points")
            print("• Future Enhancements")
    except FileNotFoundError:
        print("❌ PORTFOLIO_GUIDE.md not found!")

def main():
    print("🎓 Welcome to the Advanced Geospatial Classification Project!")
    print("This project demonstrates advanced skills in computer vision, geospatial analysis, and web development.")
    
    while True:
        show_menu()
        choice = input("Enter your choice (1-6): ").strip()
        
        if choice == "1":
            run_cnn_enhanced_app()
        elif choice == "2":
            run_advanced_app()
        elif choice == "3":
            run_basic_app()
        elif choice == "4":
            show_features()
            input("\nPress Enter to continue...")
        elif choice == "5":
            show_documentation()
            input("\nPress Enter to continue...")
        elif choice == "6":
            print("\n👋 Thank you for exploring the Advanced Geospatial Classification Project!")
            print("Remember to check out PORTFOLIO_GUIDE.md for complete documentation.")
            break
        else:
            print("\n❌ Invalid choice. Please enter 1, 2, 3, 4, 5, or 6.")

if __name__ == "__main__":
    main()