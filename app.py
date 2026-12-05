"""Hide, read and measure secret messages in WAV files.

    python app.py                  (menu that asks for everything)
    python app.py list
    python app.py embed "song.wav"
    python app.py batch
    python app.py plot "song.wav" "song_stego.wav"
    python app.py extract "song_stego.wav"
    python app.py metrics "song.wav" "song_stego.wav"
"""

import argparse
import csv
import sys
from getpass import getpass
from pathlib import Path

import numpy as np

from stego import audio, crypto, dsss, frame

BASE = Path(__file__).resolve().parent  # the folder that holds app.py
INPUT = BASE / "audio/input"
OUTPUT = BASE / "audio/output"
RESULTS = BASE / "audio/results.csv"
PLOTS = BASE / "audio/plots"
OVERHEAD = 48  # 4 header + 16 salt + 12 IV + 16 tag


def find(name, folder):
    """Accepts a full path, or just a file name inside the given folder."""
    for path in (Path(name), folder / name):
        if path.is_file():
            return path
    raise ValueError(f"File not found: {name} (looked here and in {folder})")


def capacity(frames):
    return max(0, frames // dsss.SPREADING_FACTOR // 8 - OVERHEAD)


def measure(original, stego):
    noise = stego - original
    mse = np.mean(noise ** 2)
    if mse == 0:
        return None
    return {
        "snr_db": 10 * np.log10(np.mean(original ** 2) / mse),
        "psnr_db": 10 * np.log10(1 / mse),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "mae": np.mean(np.abs(noise)),
    }


def show_metrics(values):
    if values is None:
        print("  The two files are identical in the first channel.")
        return
    print(f"  SNR : {values['snr_db']:.2f} dB")
    print(f"  PSNR: {values['psnr_db']:.2f} dB")
    print(f"  MSE : {values['mse']:.8f}")
    print(f"  RMSE: {values['rmse']:.8f}")
    print(f"  MAE : {values['mae']:.8f}")


def input_files():
    return sorted(p for p in INPUT.iterdir() if p.suffix.lower() == ".wav")


def get_message(args, prompt):
    if args.message_file:
        message = Path(args.message_file).read_text(encoding="utf-8")
    elif args.message is not None:
        message = args.message
    else:
        message = input(prompt)
    if not message:
        raise ValueError("The message is empty")
    return message


def new_passphrase(given):
    passphrase = given or getpass("Passphrase: ")
    if not given and getpass("Repeat passphrase: ") != passphrase:
        raise ValueError("Passphrases do not match")
    if not passphrase:
        raise ValueError("The passphrase is empty")
    return passphrase


def hide(source, target, message, passphrase):
    """Hides the message, then verifies and measures the saved file."""
    samples, rate, depth = audio.read_wav(source)
    size, limit = len(message.encode("utf-8")), capacity(len(samples))
    if size > limit:
        raise ValueError(f"Message too long: {size} bytes, but this file holds at most {limit}")

    bits = frame.make_frame(crypto.encrypt(message.encode("utf-8"), passphrase))
    pn = dsss.pn_sequence(passphrase)
    stego = samples.copy()
    stego[:, 0] = dsss.embed(samples[:, 0], bits, pn, step=2.0 ** (1 - depth))
    audio.write_wav(target, stego, rate, depth)

    saved = audio.read_wav(target)[0][:, 0]
    return {
        "recovered": read_message(saved, passphrase, pn),
        "message_bytes": size,
        "max_bytes": limit,
        "ber": np.mean(dsss.extract(saved, pn, len(bits)) != bits),
        **(measure(samples[:, 0], saved) or {}),
    }


def read_message(samples, passphrase, pn):
    """Extracts and decrypts the message hidden in one channel of audio."""
    failure = "No message could be read: wrong passphrase, or the file has no valid message"
    header = dsss.extract(samples, pn, frame.HEADER_BITS)
    length = int.from_bytes(frame.bits_to_bytes(header), "big")
    if len(header) < frame.HEADER_BITS or length * 8 > len(samples) // len(pn) - frame.HEADER_BITS:
        raise ValueError(failure)
    payload = frame.bits_to_bytes(dsss.extract(samples, pn, length * 8, frame.HEADER_BITS))
    try:
        return crypto.decrypt(payload, passphrase).decode("utf-8")
    except ValueError:
        raise ValueError(failure) from None


def cmd_list(args):
    files = input_files()
    if not files:
        print(f"No WAV files yet. Copy some into: {INPUT.resolve()}")
    for path in files:
        try:
            samples, rate, depth = audio.read_wav(path)
        except Exception as error:
            print(f"{path.name}: cannot read ({str(error) or 'not a valid WAV file'})")
            continue
        print(f"{path.name}: {len(samples) / rate:.1f} s, {depth}-bit, "
              f"{samples.shape[1]} channel(s), max message {capacity(len(samples))} bytes")


def cmd_embed(args):
    source = find(args.file, INPUT)
    target = Path(args.output) if args.output else OUTPUT / f"{source.stem}_stego.wav"
    if target.resolve() == source.resolve():
        raise ValueError("Output must be different from the original file")

    limit = capacity(len(audio.read_wav(source)[0]))
    if limit == 0:
        raise ValueError("This audio file is too short to hold a message")
    message = get_message(args, f"Message to hide (max {limit} bytes): ")
    size = len(message.encode("utf-8"))
    if size > limit:
        raise ValueError(f"Message too long: {size} bytes, but this file holds at most {limit}")

    result = hide(source, target, message, new_passphrase(args.passphrase))
    print(f"\nSaved: {target}")
    print(f"  Hidden message (read back from the saved file): {result['recovered']}")
    print(f"  Message : {size} of {limit} bytes")
    print(f"  BER : {result['ber']:.4f}")
    show_metrics(result)


def cmd_batch(args):
    files = input_files()
    if not files:
        raise ValueError(f"No WAV files in {INPUT}")
    message = get_message(args, f"Message to hide in all {len(files)} file(s): ")
    size = len(message.encode("utf-8"))
    passphrase = new_passphrase(args.passphrase)

    rows = []
    print(f"\n{'File':<32} {'Status':<8} {'Bytes':>9} {'BER':>7} {'SNR dB':>7}")
    for source in files:
        target = OUTPUT / f"{source.stem}_stego.wav"
        row = {"file": source.name, "status": "FAILED", "message_bytes": size}
        try:
            result = hide(source, target, message, passphrase)
            if result.pop("recovered") != message:
                raise ValueError("The message read back does not match")
            row.update(result, status="OK", output=str(target))
            print(f"{source.name:<32} {'OK':<8} {size:>4}/{row['max_bytes']:<4} "
                  f"{row['ber']:>7.4f} {row['snr_db']:>7.2f}")
        except Exception as error:
            row["reason"] = str(error) or "not a valid WAV file"
            print(f"{source.name:<32} {'FAILED':<8} {row['reason']}")
        rows.append(row)

    columns = ["file", "status", "message_bytes", "max_bytes", "ber", "snr_db",
               "psnr_db", "mse", "rmse", "mae", "output", "reason"]
    with open(RESULTS, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    succeeded = sum(row["status"] == "OK" for row in rows)
    print(f"\n{succeeded} of {len(rows)} file(s) succeeded. Results saved to {RESULTS}")


def cmd_extract(args):
    source = find(args.file, OUTPUT)
    passphrase = args.passphrase or getpass("Passphrase: ")
    samples = audio.read_wav(source)[0][:, 0]
    message = read_message(samples, passphrase, dsss.pn_sequence(passphrase))
    print(f"Hidden message: {message}")


def load_pair(original, stego):
    """Loads the first channel of two files that can be compared."""
    first_path, second_path = find(original, INPUT), find(stego, OUTPUT)
    first, rate1, _ = audio.read_wav(first_path)
    second, rate2, _ = audio.read_wav(second_path)
    if len(first) != len(second) or rate1 != rate2:
        raise ValueError("These files differ in length or sample rate, so they cannot be compared")
    return first[:, 0], second[:, 0], rate1, second_path


def cmd_metrics(args):
    original, stego, _, _ = load_pair(args.original, args.stego)
    show_metrics(measure(original, stego))


def cmd_plot(args):
    from plots import plot_comparison  # loaded only when a plot is needed

    original, stego, rate, path = load_pair(args.original, args.stego)
    target = PLOTS / f"{path.stem}.png"
    plot_comparison(original, stego, rate, f"{Path(args.original).name} vs {path.name}", target)
    print(f"Plot saved: {target.resolve()}")


def choose(folder):
    """Shows the WAV files in a folder and returns the one the user picks."""
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".wav")
    if not files:
        raise ValueError(f"No WAV files in {folder}")
    for number, path in enumerate(files, 1):
        print(f"  {number}. {path.name}")
    answer = input("File number: ").strip()
    if not answer.isdecimal() or not 1 <= int(answer) <= len(files):
        raise ValueError("That is not one of the numbers listed")
    return files[int(answer) - 1]


def choose_pair():
    """Lists input files that have a matching _stego output and returns the chosen pair."""
    pairs = [(source, OUTPUT / f"{source.stem}_stego.wav") for source in input_files()]
    pairs = [(source, stego) for source, stego in pairs if stego.is_file()]
    if not pairs:
        raise ValueError("No original and stego pairs yet. Hide a message first (option 1 or 4)")
    for number, (source, stego) in enumerate(pairs, 1):
        print(f"  {number}. {source.name}  <->  {stego.name}")
    answer = input("Pair number: ").strip()
    if not answer.isdecimal() or not 1 <= int(answer) <= len(pairs):
        raise ValueError("That is not one of the numbers listed")
    return pairs[int(answer) - 1]


def menu():
    """Asks for everything in the terminal until the user quits."""
    while True:
        print("\n1. Hide a message\n2. Read a message\n3. List input files\n4. Hide a message in ALL input files\n5. Plot waveform and spectrogram\n6. Quit")
        try:
            option = input("Choose 1-6: ").strip()
            if option == "1":
                cmd_embed(argparse.Namespace(file=str(choose(INPUT).resolve()), message=None,
                                             message_file=None, passphrase=None, output=None))
            elif option == "2":
                cmd_extract(argparse.Namespace(file=str(choose(OUTPUT).resolve()), passphrase=None))
            elif option == "3":
                cmd_list(None)
            elif option == "4":
                cmd_batch(argparse.Namespace(message=None, message_file=None, passphrase=None))
            elif option == "5":
                original, stego = choose_pair()
                cmd_plot(argparse.Namespace(original=str(original.resolve()),
                                            stego=str(stego.resolve())))
            elif option == "6":
                return 0
            else:
                print("Please type a number from 1 to 6.")
        except (KeyboardInterrupt, EOFError):
            print()
            return 0
        except Exception as error:
            print(f"[ERROR] {error}")


def main():
    INPUT.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) == 1:
        return menu()
    parser = argparse.ArgumentParser(description="Audio steganography")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list", help="Show input files and their capacity")

    embed = commands.add_parser("embed", help="Hide a message")
    embed.add_argument("file")
    text = embed.add_mutually_exclusive_group()
    text.add_argument("-m", "--message")
    text.add_argument("-f", "--message-file")
    embed.add_argument("-p", "--passphrase")
    embed.add_argument("-o", "--output")

    batch = commands.add_parser("batch", help="Hide one message in all input files")
    text = batch.add_mutually_exclusive_group()
    text.add_argument("-m", "--message")
    text.add_argument("-f", "--message-file")
    batch.add_argument("-p", "--passphrase")

    extract = commands.add_parser("extract", help="Read a hidden message")
    extract.add_argument("file")
    extract.add_argument("-p", "--passphrase")

    metrics = commands.add_parser("metrics", help="Compare original and stego audio")
    metrics.add_argument("original")
    metrics.add_argument("stego")

    plot = commands.add_parser("plot", help="Save waveform and spectrogram plots")
    plot.add_argument("original")
    plot.add_argument("stego")

    args = parser.parse_args()
    actions = {"list": cmd_list, "embed": cmd_embed, "batch": cmd_batch,
               "extract": cmd_extract, "metrics": cmd_metrics, "plot": cmd_plot}
    try:
        actions[args.command](args)
    except Exception as error:
        print(f"[ERROR] {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())