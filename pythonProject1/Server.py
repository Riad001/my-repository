import pickle
import socket

import pandas as pd

# Server Configuration
HOST = '127.0.0.1'
PORT = 5555

print("=" * 50)
print("INTRUSION DETECTION SYSTEM - SERVER")
print("=" * 50)

# Load trained model and encoders
print("\nLoading trained models...")
try:
    model = pickle.load(open("rf_model.pkl", "rb"))
    label_encoders = pickle.load(open("label_encoders.pkl", "rb"))
    print("✓ Random Forest model loaded successfully")
    print("✓ Label encoders loaded successfully")
except Exception as e:
    print(f"Error loading models: {e}")
    print("Please ensure rf_model.pkl and label_encoders.pkl exist")
    exit()

# Get label encoder for inverse transform
le = label_encoders.get('label', None)

# Check if labels are numeric or categorical
if le is not None and hasattr(le, 'classes_') and len(le.classes_) > 0:
    labels_are_categorical = True
    print(f"✓ Label classes: {le.classes_}")
else:
    labels_are_categorical = False
    print("✓ Labels are numeric")


def preprocess_data(raw_data):
    """
    Preprocess incoming data to match training format
    """
    # Convert to DataFrame
    df = pd.DataFrame([raw_data])

    # Encode categorical columns
    for col in df.columns:
        if col in label_encoders and col != 'label':
            le_col = label_encoders[col]

            # Handle unseen categories
            test_values = df[col].astype(str)
            unseen_mask = ~test_values.isin(le_col.classes_)

            if unseen_mask.any():
                # Replace with most common value (first class)
                test_values[unseen_mask] = le_col.classes_[0]

            df[col] = le_col.transform(test_values)

    return df.values


def start_server():
    """
    Start the IDS server to receive and classify network traffic
    """
    # Create socket
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    try:
        server_socket.bind((HOST, PORT))
        server_socket.listen(5)
        print(f"\n✓ Server listening on {HOST}:{PORT}")
        print("\nWaiting for client connections...\n")

        while True:
            # Accept client connection
            client_socket, client_address = server_socket.accept()
            print(f"{'=' * 50}")
            print(f"Connection from: {client_address}")

            try:
                # Receive data from client
                data = client_socket.recv(4096).decode('utf-8')

                if data:
                    print(f"Received data from client")

                    # Parse the data (assuming it's sent as a dictionary string)
                    import ast
                    raw_data = ast.literal_eval(data)

                    # Preprocess data
                    processed_data = preprocess_data(raw_data)

                    # Make prediction
                    prediction_encoded = model.predict(processed_data)[0]

                    # Decode prediction if labels are categorical
                    if labels_are_categorical:
                        prediction = le.inverse_transform([prediction_encoded])[0]
                    else:
                        prediction = str(prediction_encoded)

                    # Get prediction probability
                    prediction_proba = model.predict_proba(processed_data)[0]
                    confidence = max(prediction_proba) * 100

                    # Prepare response
                    if prediction == 'normal':
                        result = f"✓ NORMAL TRAFFIC (Confidence: {confidence:.2f}%)"
                        status = "SAFE"
                    else:
                        result = f"⚠ ATTACK DETECTED: {prediction} (Confidence: {confidence:.2f}%)"
                        status = "THREAT"

                    print(f"Prediction: {result}")

                    # Send response back to client
                    response = f"{status}|{prediction}|{confidence:.2f}"
                    client_socket.send(response.encode('utf-8'))
                    print(f"Response sent to client\n")

            except Exception as e:
                error_msg = f"Error processing request: {str(e)}"
                print(error_msg)
                client_socket.send(error_msg.encode('utf-8'))

            finally:
                client_socket.close()

    except KeyboardInterrupt:
        print("\n\nServer shutting down...")
    except Exception as e:
        print(f"Server error: {e}")
    finally:
        server_socket.close()
        print("Server closed")


if __name__ == "__main__":
    start_server()