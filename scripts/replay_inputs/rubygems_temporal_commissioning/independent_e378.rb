# Frozen transport-independent projection. Reads compact index bytes only from STDIN.
require 'json'
require 'time'
require 'rubygems'

PLAIN = /\A(?:0|[1-9][0-9]{0,8})(?:\.(?:0|[1-9][0-9]{0,8})){2}\z/
ROW = /\A([0-9][A-Za-z0-9]*(?:\.[A-Za-z0-9]+)*(?:-[A-Za-z0-9_.-]+)?) ([ -~]*?)\|([^|]+)\z/
FIELD = /\A([A-Za-z][A-Za-z0-9_]*):([^,]*)\z/
CLOCK = /\A[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\z/
PART = /\A(?:~>|>=|<=|!=|=|>|<)? ?(?:0|[1-9][0-9]{0,8})(?:\.(?:0|[1-9][0-9]{0,8})){0,3}\z/
PROBE = (1..4).flat_map do |major|
  (0..9).flat_map do |minor|
    [0,1,2,3,5,9,10,20,50,100].map { |patch| Gem::Version.new("#{major}.#{minor}.#{patch}") }
  end
end.freeze

def publication(value)
  return nil unless value && CLOCK.match?(value)
  parsed = Time.iso8601(value).utc
  return nil unless parsed.strftime('%Y-%m-%dT%H:%M:%SZ') == value && parsed.year >= 1
  parsed.to_i
rescue ArgumentError, RangeError
  nil
end

def membership(value)
  return nil unless value && value.bytesize <= 128
  parts = value.split('&', -1)
  return nil if parts.empty? || parts.size > 8 || !parts.all? { |part| PART.match?(part) }
  req = Gem::Requirement.new(*parts)
  PROBE.map { |version| req.satisfied_by?(version) ? '1' : '0' }.join
end

def projection(body)
  raise ArgumentError unless body.bytesize.between?(1, 524_288)
  raise ArgumentError unless body.dup.force_encoding('UTF-8').valid_encoding?
  raise ArgumentError unless body.end_with?("\n") && body.index("\r").nil? && body.index("\0").nil?
  offset = 0
  started = false
  seen = {}
  rows = []
  excluded = Hash.new(0)
  body.each_line.with_index do |source, line_index|
    line = source.byteslice(0, source.bytesize - 1)
    begin
      unless started
        raise ArgumentError unless line_index <= 8 && offset + line.bytesize <= 1024
        started = (line == '---')
        next
      end
      raise ArgumentError unless line.bytesize.between?(1, 8192) && line.bytes.all? { |b| b.between?(32, 126) }
      whole = ROW.match(line)
      raise ArgumentError unless whole && line.count('|') == 1
      id = whole[1]
      raise ArgumentError if seen.key?(id)
      seen[id] = true
      fields = {}
      field_at = whole.begin(3)
      whole[3].split(',', -1).each do |component|
        part = FIELD.match(component)
        raise ArgumentError unless part
        key, value = part.captures
        raise ArgumentError if fields.key?(key)
        unless ['ruby', 'created_at'].include?(key)
          raise ArgumentError if value.empty? || value.include?(':')
        end
        fields[key] = [value, [offset + field_at + part.begin(2), offset + field_at + part.end(2)]]
        field_at += component.bytesize + 1
      end
      raise ArgumentError unless fields['checksum'] && /\A[0-9a-f]{64}\z/.match?(fields['checksum'][0])
      unless PLAIN.match?(id)
        excluded[id.include?('-') ? 'suffix' : 'nonplain'] += 1
        next
      end
      raise ArgumentError if fields.key?('platform')
      ruby, ruby_span = fields.fetch('ruby', [nil, nil])
      clock, clock_span = fields.fetch('created_at', [nil, nil])
      rows << [id, publication(clock), ruby, membership(ruby), [offset, offset + id.bytesize], clock_span, ruby_span]
    ensure
      offset += source.bytesize
    end
  end
  raise ArgumentError unless started && !rows.empty? && seen.size <= 4000
  { 'rows' => rows, 'excluded' => excluded }
end

begin
  STDIN.binmode
  STDOUT.write(JSON.generate(projection(STDIN.read(524_289))))
rescue ArgumentError, RangeError
  STDOUT.write('null')
end
