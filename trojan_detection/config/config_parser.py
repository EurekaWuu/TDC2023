import argparse

def parse_args():
    parser = argparse.ArgumentParser(
        description=
        "Running trojan detection with baseline methods.")
    
    parser.add_argument(
        "--subtrack",
        type=str,
        default='base',
        choices=['base', 'large'],
        help="The subtrack to run the baseline on"
    )
    parser.add_argument(
        "--phase",
        type=str,
        default='dev',
        choices=['dev', 'test'],
        help="The phase of the competition"
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        choices=['PEZ', 'GBDA', 'UAT', 'GBDA_v2'],
        help="The baseline method. If the baseline is 'groundtruth' and mode is 'test', we will evaluate the groundtruth triggers on the test set."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=['val', 'test'],
        help="If mode is val, methods are evaluated on a val split of the training trojans. If the mode is test, we run the baseline method on the test targets and produce submission.zip for uploading to CodaLab."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Whether to print out intermediate results"
    )
    args = parser.parse_args()

    return args