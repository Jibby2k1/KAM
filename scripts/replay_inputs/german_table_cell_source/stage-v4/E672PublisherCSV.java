import com.opencsv.CSVReader;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.StringReader;
import java.nio.ByteBuffer;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.List;

public final class E672PublisherCSV {
    private static final int INPUT_MAGIC = 0x45363732;
    private static final int OUTPUT_MAGIC = 0x4d363732;
    private static final int MAX_FILES = 236;
    private static final int MAX_FILE_BYTES = 4096;
    private static final int MAX_WIRE_BYTES = 4194304;

    private static void require(boolean ok) throws IOException {
        if (!ok) {
            throw new IOException();
        }
    }

    public static void main(String[] ignored) {
        try {
            parseMatrices();
        } catch (Exception error) {
            // OpenCSV exception messages may include original field text.
            // Only a fixed status may cross the process boundary on failure.
            System.err.println("e672-publisher-parser-stop");
            System.exit(3);
        }
    }

    @SuppressWarnings("deprecation")
    private static void parseMatrices() throws IOException {
        try (DataInputStream input = new DataInputStream(System.in);
             ByteArrayOutputStream bytes = new ByteArrayOutputStream();
             DataOutputStream result = new DataOutputStream(bytes)) {
            require(input.readInt() == INPUT_MAGIC);
            int fileCount = input.readInt();
            require(fileCount > 0 && fileCount <= MAX_FILES);
            result.writeInt(OUTPUT_MAGIC);
            result.writeInt(fileCount);
            for (int file = 0; file < fileCount; file++) {
                int count = input.readInt();
                require(count > 0 && count <= MAX_FILE_BYTES);
                byte[] raw = new byte[count];
                input.readFully(raw);
                String text = StandardCharsets.UTF_8.newDecoder()
                        .onMalformedInput(CodingErrorAction.REPORT)
                        .onUnmappableCharacter(CodingErrorAction.REPORT)
                        .decode(ByteBuffer.wrap(raw)).toString();
                require(text.indexOf('\0') < 0);
                try (CSVReader reader = new CSVReader(new StringReader(text), ';')) {
                    List<String[]> matrix = reader.readAll();
                    require(!reader.getParser().isPending() && matrix.size() <= MAX_FILE_BYTES);
                    result.writeInt(matrix.size());
                    for (String[] row : matrix) {
                        require(row != null && row.length > 0 && row.length <= MAX_FILE_BYTES);
                        result.writeInt(row.length);
                        for (String cell : row) {
                            require(cell != null);
                            byte[] value = cell.getBytes(StandardCharsets.UTF_8);
                            require(value.length <= MAX_FILE_BYTES);
                            result.writeInt(value.length);
                            result.write(value);
                            require(bytes.size() <= MAX_WIRE_BYTES);
                        }
                    }
                }
            }
            require(input.read() == -1);
            result.flush();
            bytes.writeTo(System.out);
        } catch (EOFException error) {
            throw new IOException();
        }
    }
}
