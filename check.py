import argparse

import models.unet_v1 as unet_v1
import models.unet_v2 as unet_v2

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Modules to check")
    parser.add_argument(
        '--cls',
        type=str,
        nargs='+',
        default=["unet_v1"],
        help='Liste de classes'
    )
    args = parser.parse_args()
    if "unet_v1" in args.cls:
        unet_v1.check(dim=64)

    if "unet_v2" in args.cls:
        unet_v2.check(dim=64)