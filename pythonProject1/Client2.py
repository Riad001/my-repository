import socket
import pandas as pd
import time
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Client Configuration
HOST = '127.0.0.1'
PORT = 5555

print("=" * 60)
print("INTRUSION DETECTION SYSTEM - CLIENT")
print("Real-Time Traffic Monitoring: Normal & Attack Simulation")
print("=" * 60)

# Load test data
print("\nLoading test data...")
try:
    test_data = pd.read_csv("KDDTest.csv")
    print(f"✓ Test data loaded: {test_data.shape[0]} samples")

    # Separate normal and attack traffic
    normal_traffic = test_data[test_data['label'] == 'normal']
    attack_traffic = test_data[test_data['label'] != 'normal']

    print(f"  - Normal traffic samples: {len(normal_traffic)}")
    print(f"  - Attack traffic samples: {len(attack_traffic)}")

    if len(attack_traffic) > 0:
        attack_types = attack_traffic['label'].value_counts()
        print(f"  - Attack types found: {len(attack_types)}")
        print("\n  Attack distribution:")
        for attack_type, count in attack_types.head(5).items():
            print(f"    • {attack_type}: {count} samples")

except Exception as e:
    print(f"Error loading test data: {e}")
    exit()


def send_traffic_sample(sample_data):
    """
    Send a sample of network traffic to the server for classification
    """
    try:
        # Create socket
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_socket.settimeout(5)
        client_socket.connect((HOST, PORT))

        # Convert sample to dictionary and send
        data_dict = sample_data.to_dict()
        client_socket.send(str(data_dict).encode('utf-8'))

        # Receive response
        response = client_socket.recv(4096).decode('utf-8')

        client_socket.close()
        return response

    except socket.timeout:
        return "Error: Connection timeout"
    except Exception as e:
        return f"Connection error: {e}"


# ANSI color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    BOLD = '\033[1m'


def simulate_mixed_traffic(num_normal=5, num_attacks=5, traffic_type=None):
    """
    Simulate real-time network traffic with both normal and attack samples
    """
    print(f"\n{'=' * 60}")
    print(f"SIMULATING MIXED TRAFFIC SCENARIO")
    print(f"{'=' * 60}")
    print(f"Normal traffic: {num_normal} samples")
    print(f"Attack traffic: {num_attacks} samples")
    print(f"Total samples: {num_normal + num_attacks}\n")

    results = {
        'normal_correct': 0,
        'normal_incorrect': 0,
        'attack_detected': 0,
        'attack_missed': 0,
        'samples': []
    }

    # Select samples
    normal_samples = normal_traffic.sample(n=min(num_normal, len(normal_traffic))) if len(
        normal_traffic) > 0 else pd.DataFrame()
    attack_samples = attack_traffic.sample(n=min(num_attacks, len(attack_traffic))) if len(
        attack_traffic) > 0 else pd.DataFrame()

    # Combine and shuffle to simulate realistic mixed traffic
    all_samples = pd.concat([normal_samples, attack_samples]).sample(frac=1).reset_index(drop=True)

    print("🔍 Starting traffic analysis...\n")

    for idx, (_, row) in enumerate(all_samples.iterrows(), 1):
        actual_label = row['label']
        is_normal = (actual_label == 'normal')

        # Visual indicator with colors
        print(f"  {Colors.GREEN}🟢{Colors.RESET}{Colors.RED} 🔴{Colors.RESET} {traffic_type}: {count}")

        print(f"{'─' * 60}")
        print(f"Sample #{idx:02d} | Type: {traffic_type}")
        print(f"Actual Label: {Colors.CYAN}{actual_label}{Colors.RESET}")

        # Remove label before sending (simulating unknown traffic)
        sample_without_label = row.drop('label')

        # Send to server
        print("→ Sending to IDS server...", end=" ")
        response = send_traffic_sample(sample_without_label)

        # Parse response
        try:
            status, prediction, confidence = response.split('|')

            # Determine if prediction is correct
            is_predicted_normal = (prediction == 'normal')
            is_correct = (prediction == actual_label)

            # Update statistics
            if is_normal:
                if is_correct:
                    results['normal_correct'] += 1
                    result_icon = "✅"
                else:
                    results['normal_incorrect'] += 1
                    result_icon = "❌"
            else:
                if not is_predicted_normal:
                    results['attack_detected'] += 1
                    result_icon = "✅"
                else:
                    results['attack_missed'] += 1
                    result_icon = "❌"

            # Display result
            print(f"{result_icon}")

            # Color-code the server response
            if status == "SAFE":
                print(f"Server Response: {Colors.GREEN}{status}{Colors.RESET}")
            else:
                print(f"Server Response: {Colors.RED}{status}{Colors.RESET}")

            # Color-code the prediction
            if prediction == 'normal':
                print(f"Predicted: {Colors.GREEN}{prediction}{Colors.RESET} (Confidence: {confidence}%)")
            else:
                print(f"Predicted: {Colors.RED}{prediction}{Colors.RESET} (Confidence: {confidence}%)")

            if is_correct:
                print(f"Result: {Colors.GREEN}✅ CORRECT CLASSIFICATION{Colors.RESET}")
            else:
                print(f"Result: {Colors.RED}❌ MISCLASSIFICATION{Colors.RESET}")
                if is_normal and not is_predicted_normal:
                    print(f"  {Colors.YELLOW}⚠ False Positive: Normal traffic flagged as {prediction}{Colors.RESET}")
                elif not is_normal and is_predicted_normal:
                    print(f"  {Colors.YELLOW}⚠ False Negative: {actual_label} attack missed!{Colors.RESET}")

            results['samples'].append({
                'actual': actual_label,
                'predicted': prediction,
                'confidence': float(confidence),
                'correct': is_correct,
                'is_normal': is_normal
            })

        except Exception as e:
            print(f"❌")
            print(f"Error: {response}")

        # Simulate realistic traffic delay
        time.sleep(0.5)

    # Print comprehensive summary
    print_summary(results, num_normal, num_attacks)


def print_summary(results, expected_normal, expected_attacks, actual_label=None):
    """
    Print detailed performance summary
    """
    print(f"\n{'=' * 60}")
    print("📊 DETECTION SUMMARY")
    print(f"{'=' * 60}\n")

    total = len(results['samples'])
    correct = sum(r['correct'] for r in results['samples'])

    print(f"Overall Performance:")
    print(f"  • Total Samples: {total}")
    print(f"  • Correct Classifications: {correct}")
    print(f"  • Accuracy: {(correct / total * 100):.2f}%\n")

    print(f"Normal Traffic Analysis:")
    print(f"  • Correctly identified: {results['normal_correct']}")
    print(f"  • False positives: {results['normal_incorrect']}")
    if results['normal_correct'] + results['normal_incorrect'] > 0:
        normal_accuracy = results['normal_correct'] / (results['normal_correct'] + results['normal_incorrect']) * 100
        print(f"  • Normal traffic accuracy: {normal_accuracy:.2f}%\n")

    print(f"Attack Traffic Analysis:")
    print(f"  • Successfully detected: {results['attack_detected']}")
    print(f"  • Missed (False negatives): {results['attack_missed']}")
    if results['attack_detected'] + results['attack_missed'] > 0:
        detection_rate = results['attack_detected'] / (results['attack_detected'] + results['attack_missed']) * 100
        print(f"  • Attack detection rate: {detection_rate:.2f}%\n")

    # Traffic type breakdown (showing ALL predictions)
    print(f"Predicted Traffic Breakdown:")
    traffic_types = {}
    for sample in results['samples']:
        predicted_type = sample['predicted']
        traffic_types[predicted_type] = traffic_types.get(predicted_type, 0) + 1

    # Sort with 'normal' first, then attacks alphabetically
    sorted_types = sorted(traffic_types.items(), key=lambda x: (x[0] != 'normal', x[0]))

    for _, count in sorted_types:
        traffic_type = f"{Colors.GREEN}🟢{Colors.RESET}{Colors.RED} 🔴{Colors.RESET} {actual_label.upper()}"

    print(f"\n{'=' * 60}")


def balanced_simulation():
    """
    Run a balanced simulation with equal normal and attack traffic
    """
    print("\n🎯 Running balanced traffic simulation...")
    simulate_mixed_traffic(num_normal=5, num_attacks=5)


def attack_heavy_simulation():
    """
    Simulate attack-heavy scenario
    """
    print("\n⚠️  Running attack-heavy simulation...")
    simulate_mixed_traffic(num_normal=2, num_attacks=8)


def normal_heavy_simulation():
    """
    Simulate normal-heavy scenario
    """
    print("\n✅ Running normal-heavy simulation...")
    simulate_mixed_traffic(num_normal=8, num_attacks=2)


def interactive_mode():
    """
    Interactive mode for manual testing
    """
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE")
    print("=" * 60)

    while True:
        print("\n📋 Options:")
        print("1. Send random NORMAL traffic")
        print("2. Send random ATTACK traffic")
        print("3. Balanced simulation (5 normal + 5 attacks)")
        print("4. Attack-heavy simulation (2 normal + 8 attacks)")
        print("5. Normal-heavy simulation (8 normal + 2 attacks)")
        print("6. Custom simulation")
        print("7. Exit")

        choice = input("\n➤ Enter choice (1-7): ").strip()

        if choice == '1':
            if len(normal_traffic) > 0:
                sample = normal_traffic.sample(n=1).iloc[0]
                print(f"\n{Colors.GREEN}🟢 Sending NORMAL traffic...{Colors.RESET}")
                print(f"Actual Label: {sample['label']}")
                sample_without_label = sample.drop('label')
                response = send_traffic_sample(sample_without_label)
                print(f"Server Response: {response}\n")
            else:
                print("No normal traffic samples available!")

        elif choice == '2':
            if len(attack_traffic) > 0:
                sample = attack_traffic.sample(n=1).iloc[0]
                print(f"\n{Colors.RED}🔴 Sending ATTACK traffic...{Colors.RESET}")
                print(f"Actual Label: {sample['label']}")
                sample_without_label = sample.drop('label')
                response = send_traffic_sample(sample_without_label)
                print(f"Server Response: {response}\n")
            else:
                print("No attack traffic samples available!")

        elif choice == '3':
            balanced_simulation()

        elif choice == '4':
            attack_heavy_simulation()

        elif choice == '5':
            normal_heavy_simulation()

        elif choice == '6':
            try:
                num_normal = int(input("Number of normal traffic samples: ").strip())
                num_attacks = int(input("Number of attack traffic samples: ").strip())
                simulate_mixed_traffic(num_normal, num_attacks)
            except ValueError:
                print("Invalid numbers!")

        elif choice == '7':
            print("\n👋 Exiting...")
            break
        else:
            print("❌ Invalid choice")


if __name__ == "__main__":
    print("\n🔌 Testing connection to IDS server...")

    try:
        # Test connection
        test_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        test_socket.settimeout(2)
        test_socket.connect((HOST, PORT))
        test_socket.close()
        print("✅ Successfully connected to server\n")

        # Run default balanced simulation
        balanced_simulation()

        # Optional: Interactive mode
        print("\n" + "=" * 60)
        interactive = input("\n🎮 Enter interactive mode? (y/n): ").strip().lower()
        if interactive == 'y':
            interactive_mode()

    except ConnectionRefusedError:
        print("❌ Cannot connect to server!")
        print(f"Please start the server first: python server.py")
    except Exception as e:
        print(f"❌ Error: {e}")
