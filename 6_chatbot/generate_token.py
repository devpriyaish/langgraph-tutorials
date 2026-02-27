#!/usr/bin/env python3
"""
Generate LiveKit access token for testing
"""
import os
from livekit import api
from dotenv import load_dotenv

load_dotenv()

def generate_token(room_name="test-room", identity="user-test"):
    """Generate a LiveKit access token"""
    
    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")
    
    if not api_key or not api_secret:
        print("❌ Error: LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set in .env file")
        return None
    
    # Create token
    token = api.AccessToken(api_key, api_secret)
    token.with_identity(identity)
    token.with_name("Test User")
    token.with_grants(api.VideoGrants(
        room_join=True,
        room=room_name,
        can_publish=True,
        can_subscribe=True,
    ))
    
    jwt_token = token.to_jwt()
    
    print("=" * 60)
    print("✅ LiveKit Access Token Generated!")
    print("=" * 60)
    print(f"\n📍 Room: {room_name}")
    print(f"👤 Identity: {identity}")
    print(f"\n🔑 Token:\n{jwt_token}")
    print("\n" + "=" * 60)
    print("\n💡 Copy the token above and paste it into the test client!")
    print("\n")
    
    return jwt_token

if __name__ == "__main__":
    import sys
    
    room = sys.argv[1] if len(sys.argv) > 1 else "test-room"
    identity = sys.argv[2] if len(sys.argv) > 2 else "user-test"
    
    generate_token(room, identity)