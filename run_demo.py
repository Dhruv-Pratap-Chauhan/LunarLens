"""
CLI Demo Runner for Chandrayaan-2 Lunar Image Registration.

Usage:
    python run_demo.py
    python run_demo.py --source path/to/source.png --reference path/to/ref.png
    python run_demo.py --clahe-clip 4.0 --ransac-thresh 1.5 --hierarchical --no-mc-dropout
"""

import argparse
import sys
import os

# Ensure package root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import print_config, SAMPLE_DIR
from src.generate_sample_data import create_lunar_test_pair
from src.pipeline import LunarRegistrationPipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description="Chandrayaan-2 Multi-Modal Image Registration")
    parser.add_argument("--source", type=str, default=None, help="Path to moving source image")
    parser.add_argument("--reference", type=str, default=None, help="Path to fixed reference basemap")
    parser.add_argument("--device", type=str, default=None, help="Device to run on (mps, cuda, cpu)")
    parser.add_argument("--generate-new", action="store_true", help="Generate fresh synthetic lunar test data")
    parser.add_argument("--clahe-clip", type=float, default=3.0, help="CLAHE illumination clip limit (default 3.0)")
    parser.add_argument("--ransac-thresh", type=float, default=None,
                        help="RANSAC inlier threshold in px (default: RANSAC_THRESHOLD in src/config.py)")
    parser.add_argument("--no-mc-dropout", action="store_true", help="Skip MC Dropout uncertainty estimation")
    parser.add_argument("--hierarchical", action="store_true", help="Use 3-stage coarse-to-fine matching")

    args = parser.parse_args(argv)

    print_config()

    src_path = args.source
    ref_path = args.reference

    if src_path is None or ref_path is None or args.generate_new:
        print("\n🌙 Generating realistic lunar test pair with sun-angle & viewpoint variation...")
        src_path, ref_path = create_lunar_test_pair()

    pipeline = LunarRegistrationPipeline(device=args.device)
    results = pipeline.run(
        source_input=src_path,
        reference_input=ref_path,
        save_visuals=True,
        output_prefix="demo_run",
        clahe_clip=args.clahe_clip,
        ransac_thresh=args.ransac_thresh,
        enable_mc_dropout=not args.no_mc_dropout,
        enable_hierarchical=args.hierarchical,
    )

    print("\n✅ Demo run successfully completed!")
    print(f"👉 Output visualization saved in: output/demo_run_dashboard.png")
    print(f"👉 Match correspondences saved in: output/demo_run_matches.png")


if __name__ == "__main__":
    main()
