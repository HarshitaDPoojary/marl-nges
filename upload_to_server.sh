#!/bin/bash
# Upload visualization files to your Linux server
# Usage: ./upload_to_server.sh your-server-address /path/to/marl/on/server

if [ -z "$1" ] || [ -z "$2" ]; then
    echo "Usage: ./upload_to_server.sh <server-address> <remote-path>"
    echo ""
    echo "Example:"
    echo "  ./upload_to_server.sh user@192.168.1.100 ~/marl"
    echo "  ./upload_to_server.sh myserver.edu ~/projects/adversarial-pursuit"
    echo ""
    exit 1
fi

SERVER="$1"
REMOTE_PATH="$2"

echo "============================================================"
echo "  Uploading Visualization Files to Server"
echo "============================================================"
echo "  Server: $SERVER"
echo "  Remote path: $REMOTE_PATH"
echo "============================================================"
echo ""

# Upload visualization files
echo "Uploading visualization scripts..."
scp visualize.sh \
    visualize_simple.py \
    visualize_adversarial.py \
    SERVER_QUICKSTART.md \
    VISUALIZATION_README.md \
    VISUALIZATION_FILES.md \
    "$SERVER:$REMOTE_PATH/"

if [ $? -eq 0 ]; then
    echo ""
    echo "============================================================"
    echo "  ✓ Upload Complete!"
    echo "============================================================"
    echo ""
    echo "Next steps on your server:"
    echo "  1. ssh $SERVER"
    echo "  2. cd $REMOTE_PATH"
    echo "  3. chmod +x visualize.sh"
    echo "  4. ./visualize.sh nges_standard_seed42_best 3"
    echo ""
    echo "Then download results:"
    echo "  scp $SERVER:$REMOTE_PATH/visualizations/*.png ./local_viz/"
    echo ""
else
    echo ""
    echo "ERROR: Upload failed. Check your server address and path."
    exit 1
fi
